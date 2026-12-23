"""The heatmap worker must survive a lost / unreachable camera and keep up with
live video (it used to read a dead connection forever after the first drop)."""
import threading
import time

import numpy as np

import heatmap_worker as hw


class FakeCap:
    """Gives `n` frames (None = forever, until released), then read() fails."""

    def __init__(self, n, shape=(48, 64), opened=True, frame_s=0.002):
        self.n, self.shape, self.opened, self.frame_s = n, shape, opened, frame_s
        self.reads = 0
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.opened or self.released or (self.n is not None and self.reads >= self.n):
            return False, None
        self.reads += 1
        time.sleep(self.frame_s)
        return True, np.full((*self.shape, 3), self.reads % 255, np.uint8)

    def release(self):
        self.released = True


class FakeBrain:
    def __init__(self, work_s=0.0):
        self.work_s = work_s
        self.calls = 0
        self.shapes = []
        self.setup_args = None

    def setup(self, args):
        self.setup_args = args

    def heat_mask(self, frame, now):
        self.calls += 1
        self.shapes.append(frame.shape[:2])
        time.sleep(self.work_s)
        return np.zeros(frame.shape[:2], np.uint8)


def _run(caps, brain, stop_after_s, monkeypatch, tmp_path):
    monkeypatch.setattr(hw, "RECONNECT_MIN_S", 0.01)
    monkeypatch.setattr(hw, "RECONNECT_MAX_S", 0.02)
    monkeypatch.setattr(hw, "_npy_path", lambda cam, day: str(tmp_path / f"{cam}_{day}.npy"))
    opened = []

    def open_stream(url):
        cap = caps[min(len(opened), len(caps) - 1)]
        opened.append(cap)
        return cap

    uploads = []
    stop = threading.Event()
    job = {"camera_id": "cam1", "rtsp_url": "rtsp://x/1", "model_presigned_url": "m", "interval_minutes": 30}
    t = threading.Thread(target=hw.run_heatmap, args=(job, stop), kwargs=dict(
        open_stream=open_stream,
        upload_jpg=lambda c, d, b: uploads.append(("jpg", len(b))),
        upload_npy=lambda c, d, b: uploads.append(("npy", len(b))),
        download_model=lambda u: "model.pt",
        load_brain=lambda job, download_brain: brain,
    ), daemon=True)
    t.start()
    time.sleep(stop_after_s)
    stop.set()
    t.join(timeout=15)
    assert not t.is_alive(), "worker did not stop"
    return opened, uploads


def test_reconnects_after_the_camera_drops(monkeypatch, tmp_path):
    first, second = FakeCap(n=20), FakeCap(n=None)
    brain = FakeBrain()
    opened, uploads = _run([first, second], brain, 1.0, monkeypatch, tmp_path)
    assert len(opened) >= 2 and first.released          # dropped connection closed, new one opened
    assert second.reads > 20                             # kept getting frames after the drop
    assert brain.calls > 20                              # and kept processing them
    assert ("jpg",) == tuple(x[0] for x in uploads[:1])  # final flush still happens on stop


def test_unreachable_camera_at_start_is_retried_not_exited(monkeypatch, tmp_path):
    down, up = FakeCap(n=0, opened=False), FakeCap(n=None)
    brain = FakeBrain()
    opened, _ = _run([down, down, up], brain, 1.0, monkeypatch, tmp_path)
    assert len(opened) >= 3 and brain.setup_args is not None and brain.calls > 0


def test_stop_while_camera_is_down_returns_without_upload(monkeypatch, tmp_path):
    brain = FakeBrain()
    opened, uploads = _run([FakeCap(n=0, opened=False)], brain, 0.3, monkeypatch, tmp_path)
    assert uploads == [] and brain.setup_args is None and len(opened) >= 1


def test_slow_detector_does_not_slow_down_reading(monkeypatch, tmp_path):
    cap = FakeCap(n=None, frame_s=0.004)       # ~250 fps camera
    brain = FakeBrain(work_s=0.05)              # detector: ~20 per second
    _run([cap], brain, 1.2, monkeypatch, tmp_path)
    assert cap.reads > brain.calls * 3          # connection read at full speed, detector takes newest frame
    assert brain.calls >= 10


def test_new_resolution_after_reconnect_is_resized(monkeypatch, tmp_path):
    first, second = FakeCap(n=10, shape=(48, 64)), FakeCap(n=None, shape=(96, 128))
    brain = FakeBrain()
    _run([first, second], brain, 1.0, monkeypatch, tmp_path)
    assert brain.shapes and all(s == (48, 64) for s in brain.shapes)
