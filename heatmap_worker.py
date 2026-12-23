"""People dwell-heatmap worker. Runs (in a thread) while a camera's heatmap job
is active: grabs frames, detects people, accumulates dwell-seconds on the exact
people pixels, and every `interval_minutes` renders the heatmap over a clean
background and uploads it to S3. Resets each new (local) day.

All I/O is injected (open_stream / upload_jpg / upload_npy / download_model) so
the math is testable and the agent owns the RTSP/S3 specifics.
"""
import datetime as _dt
import logging
import os
import tempfile
import threading
import time

# Set FFmpeg socket timeouts BEFORE importing cv2 (same as worker.py) so a
# wedged RTSP connection can't block the heatmap worker indefinitely.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "stimeout;5000000|rw_timeout;5000000",
)

import cv2

from heatmap_core import DwellHeatmap, render, save_raw, load_raw
from heatmap_brain_loader import load_brain as _default_load_brain
import heatmap_brain_default as _DEFAULT_BRAIN

# If a loaded cloud brain throws on this many CONSECUTIVE frames, give up on it
# and switch to the built-in default brain (self-heal a runtime-broken brain).
_BRAIN_ERROR_LIMIT = 10

log = logging.getLogger("heatmap_worker")


def local_day(ts: float) -> str:
    """Local-time date (store-local) as YYYY-MM-DD for the given epoch seconds."""
    return _dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


WARMUP_SECONDS = 60  # upload a first heatmap this soon after start (then every interval)

# The accumulator is only persisted to local disk as a side effect of _flush(),
# which also renders + uploads to S3 and only runs every `interval_minutes`
# (default 30). If the worker crashes between flushes, everything accumulated
# since the last one is lost. This is a separate, much cheaper LOCAL-ONLY save
# (no render, no S3 upload) so a crash loses at most ~1 minute of dwell data
# instead of up to a full interval.
LOCAL_SAVE_INTERVAL_S = 60


def due_to_upload(last_upload_ts: float, now_ts: float, interval_minutes: int) -> bool:
    return (now_ts - last_upload_ts) >= interval_minutes * 60


RECONNECT_MIN_S = 1     # first wait after the camera is lost / can't be opened
RECONNECT_MAX_S = 30    # waits double up to this


class _FrameReader:
    """Reads the camera in its own thread and keeps ONLY the newest frame.

    Why: people detection on every frame is slower than live video. Reading and
    detecting in one loop made the worker fall behind; the camera (or MediaMTX)
    then cut the slow connection, and the old loop kept reading the dead
    connection forever (no reconnect, no heatmap, CPU spinning). Here the
    connection is always read at full speed, the detector takes the newest frame
    when it's ready, and a lost / unopenable camera is reconnected with backoff
    (1 s, 2 s, 4 s ... 30 s) -- the same way worker.py does.
    """

    def __init__(self, open_stream, url: str, cam: str):
        self._open = open_stream
        self._url = url
        self._cam = cam
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="heatmap-reader", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        backoff = RECONNECT_MIN_S
        was_connected = False
        while not self._stop.is_set():
            cap = None
            got_frames = False
            try:
                cap = self._open(self._url)
                opened = getattr(cap, "isOpened", lambda: True)()
                while opened and not self._stop.is_set():
                    try:
                        ok, frame = cap.read()
                    except Exception:
                        ok, frame = False, None
                    if not ok or frame is None:
                        break
                    if not got_frames:
                        got_frames = True
                        log.info("heatmap[%s]: camera connected", self._cam)
                    with self._cond:
                        self._frame = frame
                        self._seq += 1
                        self._cond.notify_all()
            except Exception as e:
                log.warning("heatmap[%s]: camera error: %s", self._cam, e)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
            if self._stop.is_set():
                break
            if got_frames:
                backoff = RECONNECT_MIN_S      # it worked until now: reconnect quickly
            if got_frames or was_connected:
                log.warning("heatmap[%s]: lost the camera — reconnecting in %ss", self._cam, backoff)
            else:
                log.warning("heatmap[%s]: cannot open the camera — retrying in %ss", self._cam, backoff)
            was_connected = got_frames
            self._stop.wait(backoff)
            backoff = min(RECONNECT_MAX_S, backoff * 2)

    def latest(self, after_seq: int, timeout: float):
        """(seq, frame) of a frame newer than after_seq, or (after_seq, None) after timeout."""
        with self._cond:
            if self._seq <= after_seq:
                self._cond.wait(timeout)
            if self._seq <= after_seq:
                return after_seq, None
            return self._seq, self._frame

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)


def _npy_path(cam: str, day: str) -> str:
    return os.path.join(tempfile.gettempdir(), f"heatmap_{cam}_{day}.npy")


def run_heatmap(job, stop_flag, *, open_stream, upload_jpg, upload_npy, download_model,
                download_brain=None, load_brain=_default_load_brain):
    """Run the dwell-heatmap loop for one camera until stop_flag is set.

    The detection + dwell logic lives in a "brain" module (downloaded from the
    cloud when the job carries brain_presigned_url, else the baked-in default).
    This runner just opens the stream, times frames, accumulates the brain's
    per-frame heat mask, renders, uploads, and resets daily.

    job: camera_id, rtsp_url, interval_minutes, model_presigned_url, conf,
         dwell_seconds, brain_presigned_url, brain_version.
    open_stream(rtsp) -> cv2.VideoCapture-like. upload_jpg/upload_npy(cam, day, bytes).
    download_model(url) -> local .pt path. download_brain(url) -> local .py path.
    """
    cam = job["camera_id"]
    interval = int(job.get("interval_minutes", 30))
    conf = float(job.get("conf", 0.3))
    # Only people who stay put this long count as "dwelling" — walk-throughs are
    # ignored. The brain owns the detector + dwell gate; tracking stays on.
    dwell_seconds = float(job.get("dwell_seconds", 2.0))
    move_frac = float(job.get("move_frac", 0.5))

    model_path = download_model(job["model_presigned_url"])
    brain = load_brain(job, download_brain=(download_brain or (lambda u: u)))

    reader = _FrameReader(open_stream, job["rtsp_url"], cam)
    try:
        _run_loop(job, stop_flag, reader, cam, interval, conf, dwell_seconds, move_frac,
                  model_path, brain, upload_jpg, upload_npy)
    finally:
        reader.stop()


def _run_loop(job, stop_flag, reader, cam, interval, conf, dwell_seconds, move_frac,
              model_path, brain, upload_jpg, upload_npy):
    # Wait for the first frame. A camera that can't be reached is retried by the
    # reader (with backoff) instead of exiting -- the old exit made the agent
    # respawn the worker (and reload the model) every ~20 s for an offline camera.
    seq, frame = 0, None
    while frame is None:
        if stop_flag.is_set():
            log.info("heatmap[%s]: stopped before the camera answered", cam)
            return
        seq, frame = reader.latest(seq, timeout=1.0)

    h, w = frame.shape[:2]
    brain.setup({
        "model_path": model_path, "conf": conf, "dwell_seconds": dwell_seconds,
        "move_frac": move_frac, "width": w, "height": h, "camera_id": cam,
    })
    day = local_day(time.time())
    hm = DwellHeatmap(h, w)
    resumed = load_raw(_npy_path(cam, day))
    if resumed is not None and resumed.shape == hm.accumulator.shape:
        hm.accumulator = resumed
        log.info("heatmap[%s]: resumed %s from saved accumulator", cam, day)
    background = frame.copy()
    now0 = time.time()
    prev_t = now0
    # Do NOT flush at startup (the accumulator is empty). Flush a first image
    # after a short warmup so the user sees heat quickly, then every interval.
    last_upload = now0
    last_local_save = now0
    warmup_done = False
    brain_errors = 0

    log.info("heatmap[%s]: started (%dx%d, interval=%dm)", cam, w, h, interval)
    while not stop_flag.is_set():
        # Newest frame only (older ones are skipped, so the worker never falls
        # behind live video). None = no new frame yet / camera reconnecting.
        seq, frame = reader.latest(seq, timeout=1.0)
        if frame is None:
            continue
        if frame.shape[:2] != (h, w):
            # Camera came back with another resolution: keep the heatmap's size.
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        now = time.time()
        dt = now - prev_t
        prev_t = now
        if dt <= 0 or dt > 1.0:        # guard first frame / stalls
            dt = 0.1

        today = local_day(now)
        if today != day:               # new day -> fresh background + accumulator
            day = today
            hm = DwellHeatmap(h, w)
            if hasattr(brain, "reset"):
                brain.reset()
            background = frame.copy()
            last_upload = now
            last_local_save = now
            warmup_done = False
            log.info("heatmap[%s]: new day %s, reset", cam, day)

        try:
            mask = brain.heat_mask(frame, now)     # 255 where heat should be added
            brain_errors = 0
        except Exception as e:
            brain_errors += 1
            log.warning("heatmap[%s]: brain error (%d): %s", cam, brain_errors, e)
            # A cloud brain that loaded but keeps crashing: switch to the safe
            # built-in default so the heatmap keeps working instead of going blank.
            if brain_errors >= _BRAIN_ERROR_LIMIT and brain is not _DEFAULT_BRAIN:
                log.warning("heatmap[%s]: brain failing — falling back to default brain", cam)
                brain = _DEFAULT_BRAIN
                try:
                    brain.setup({
                        "model_path": model_path, "conf": conf, "dwell_seconds": dwell_seconds,
                        "move_frac": move_frac, "width": w, "height": h, "camera_id": cam,
                    })
                    brain_errors = 0
                except Exception as e2:
                    log.warning("heatmap[%s]: default brain setup failed: %s", cam, e2)
            continue
        hm.add(mask, dt)

        # First image after WARMUP_SECONDS of accumulation, then every interval.
        should_flush = (
            (not warmup_done and (now - last_upload) >= WARMUP_SECONDS)
            or due_to_upload(last_upload, now, interval)
        )
        if should_flush:
            _flush(cam, day, hm, background, upload_jpg, upload_npy)
            last_upload = now
            last_local_save = now
            warmup_done = True
        elif (now - last_local_save) >= LOCAL_SAVE_INTERVAL_S:
            # Cheap local-only checkpoint between cloud flushes, so a crash
            # right before the next interval doesn't wipe ~30 minutes of dwell.
            save_raw(hm.accumulator, _npy_path(cam, day))
            last_local_save = now

    # final flush on stop so the latest dwell isn't lost
    _flush(cam, day, hm, background, upload_jpg, upload_npy)
    log.info("heatmap[%s]: stopped", cam)


def _flush(cam, day, hm, background, upload_jpg, upload_npy):
    overlay = render(hm.accumulator, background)
    ok_jpg, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok_jpg:
        return
    try:
        upload_jpg(cam, day, buf.tobytes())
        path = _npy_path(cam, day)
        save_raw(hm.accumulator, path)
        with open(path, "rb") as f:
            upload_npy(cam, day, f.read())
    except Exception as e:
        log.warning("heatmap[%s]: upload failed: %s", cam, e)


def _main():
    """Subprocess entrypoint. Spawned by the poller:
        python heatmap_worker.py --job '<json>'
    Builds the real RTSP/model/S3 dependencies from the agent config and runs
    the dwell-heatmap loop until SIGTERM/SIGINT.
    """
    import argparse
    import json
    import signal
    import threading

    from api_client import ApiClient
    from asset_cache import fetch_to_cache
    from config_loader import load_config, setup_logging

    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, help="Heatmap job JSON")
    args = parser.parse_args()
    job = json.loads(args.job)

    cfg = load_config()
    setup_logging(cfg["log_dir"], name="agent.heatmap")
    api = ApiClient(cfg["server_url"], cfg["secret_token"])

    stop_flag = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_flag.set())
    signal.signal(signal.SIGINT, lambda *_: stop_flag.set())

    def open_stream(rtsp):
        return cv2.VideoCapture(rtsp, cv2.CAP_FFMPEG)

    def download_model(url):
        return fetch_to_cache(url, cfg["models_cache_dir"], ".pt")

    def download_brain(url):
        return fetch_to_cache(url, cfg["scripts_cache_dir"], ".py")

    def upload_jpg(cam, day, data):
        r = api.get_heatmap_upload_url(cam, day, "jpg")
        api.put_bytes(r["presigned_url"], data, "image/jpeg")

    def upload_npy(cam, day, data):
        r = api.get_heatmap_upload_url(cam, day, "npy")
        api.put_bytes(r["presigned_url"], data, "application/octet-stream")

    run_heatmap(
        job, stop_flag,
        open_stream=open_stream,
        upload_jpg=upload_jpg,
        upload_npy=upload_npy,
        download_model=download_model,
        download_brain=download_brain,
    )


if __name__ == "__main__":
    _main()
