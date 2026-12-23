"""MediaMTX manager: ONE connection per camera, shared by every reader on this device.

Why: each model, the heatmap and live view used to open their own RTSP connection to the
NVR. Recorders allow only a few connections, so several readers on one camera break the
video. MediaMTX (a small local relay) opens each camera ONCE and serves it to any number
of local readers. Proven with the fake NVR: 3 readers -> 1 NVR connection.

What this module does:
  * finds the MediaMTX program in AGENT_ROOT/tools/mediamtx/<version>/<os>/ (or downloads it
    once through a temporary cloud link -- the agent never holds S3 credentials)
  * writes a minimal, device-only config (RTSP on 127.0.0.1, TCP only, API on 127.0.0.1,
    every other server OFF -- `moq` must be off, it is on by default in 1.22)
  * starts MediaMTX and keeps it running (checked every few seconds, restarted with
    backoff, cameras re-added after a restart)
  * route(): gives readers MediaMTX's local link for a camera (adding / updating the camera
    in MediaMTX on demand), or the original link when MediaMTX is not usable ("direct")
  * near-live: a FRESH MediaMTX path per viewing session (the near-live link has its start
    time baked in), released when viewing stops
  * status(): what every camera is using -- "mediamtx" or "direct" -- for logs + heartbeat

Safety net: whenever MediaMTX is missing, stopped or failing, route() returns the original
camera link, so readers keep working the old way. Per camera too: if MediaMTX accepts a
camera but can't get its video while the camera itself works, that camera goes direct
(check_sources_once) and is tried on MediaMTX again later.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import platform
import re
import subprocess
import tarfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from agent_paths import AGENT_ROOT

log = logging.getLogger("agent.mediamtx")

MEDIAMTX_VERSION = "v1.22.1"
DEFAULT_RTSP_PORT = 8554
DEFAULT_API_PORT = 9997
HEALTH_INTERVAL_S = 5
DOWNLOAD_RETRY_S = 600          # if the download fails, try again in 10 min (direct meanwhile)
MAX_RESTART_BACKOFF_S = 60
ADD_PATH_TRIES = 3              # quick tries to add a camera before it goes direct
ADD_PATH_RETRY_S = 1
FAILED_ADD_RETRY_S = 60         # a camera MediaMTX refused is tried again after this (direct meanwhile)
LOG_ROTATE_BYTES = 10 * 1024 * 1024  # mediamtx.log is rolled to mediamtx.log.<date-time> above this size
LOG_ROLL_AT_START_BYTES = 1024 * 1024  # at (re)start, only roll a log bigger than this
LOG_KEEP_ROLLED = 5             # at most this many rolled MediaMTX logs kept locally (the log shipper uploads them)
UNUSED_PATH_GRACE_S = 120      # snapshot-only paths are kept this long after their last use
API_FAILS_BEFORE_RESTART = 3   # health checks in a row the API must miss before MediaMTX is restarted
# Per-camera video check: MediaMTX can accept a camera but still be unable to pull its video.
SOURCE_CHECK_INTERVAL_S = 10   # how often cameras in use are looked at
NOT_READY_CHECK_S = 30         # a camera in use without video this long gets tested
SOURCE_TEST_TIMEOUT_S = 15     # one open test (MediaMTX link or camera link)
SOURCE_RECHECK_S = 600         # don't test the same camera again sooner than this
PULL_FAILED_RETRY_S = 1800     # a camera that only works direct is tried on MediaMTX again after this
LIVE_DEMAND_S = 60             # live view opened a camera this recently -> it counts as "in use"
NEAR_LIVE_FAILED_S = 1800      # near-live via MediaMTX failed for a camera -> its near-live goes direct this long

PREFIX_CAMERA = "cam-"          # path named after the camera id
PREFIX_URL = "url-"             # path named after a hash of the link (no camera id known)
PREFIX_NEAR_LIVE = "nl-"        # one per near-live viewing session
MANAGED_PREFIXES = (PREFIX_CAMERA, PREFIX_URL, PREFIX_NEAR_LIVE)


def os_folder() -> str:
    """Name of the MediaMTX build for this computer (matches tools/mediamtx/<ver>/<folder>)."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "windows":
        return "windows-amd64"
    if system == "darwin":
        return "mac-arm64" if machine in ("arm64", "aarch64") else "mac-amd64"
    return "linux-amd64"


def binary_name() -> str:
    return "mediamtx.exe" if platform.system() == "Windows" else "mediamtx"


def _redact(url: str) -> str:
    if "@" not in url:
        return url
    scheme, rest = url.split("://", 1) if "://" in url else ("", url)
    return f"{scheme}://***@{rest.split('@', 1)[1]}"


def _clean(text: str) -> str:
    """Strip anything secret from text that goes to logs / heartbeat / the dashboard:
    query strings (presigned S3 signatures) and user:password in links."""
    text = re.sub(r"(rtsps?|https?)://[^@/\s]+@", r"\1://***@", str(text))
    return re.sub(r"\?[^\s'\"]*", "?...", text)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class MediaMTXManager:
    def __init__(self, cfg: dict, stop_event: threading.Event,
                 get_download: Optional[Callable[[str, str], dict]] = None,
                 http_get: Callable[..., Any] = requests.get):
        mcfg = cfg.get("mediamtx") or {}
        self.enabled = bool(mcfg.get("enabled", True))
        self.version = mcfg.get("version", MEDIAMTX_VERSION)
        self.rtsp_port = int(mcfg.get("rtsp_port", DEFAULT_RTSP_PORT))
        self.api_port = int(mcfg.get("api_port", DEFAULT_API_PORT))
        self.home = Path(mcfg.get("home") or (AGENT_ROOT / "tools" / "mediamtx"))
        self.binary_override = mcfg.get("binary")
        self.stop_event = stop_event
        self._get_download = get_download      # (os_folder, version) -> {url, sha256, archive}
        self._http_get = http_get
        self.api = f"http://127.0.0.1:{self.api_port}/v3"
        self.log_path = Path(cfg.get("log_dir") or (AGENT_ROOT / "logs")) / "mediamtx.log"

        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen] = None
        self._healthy = False
        self._healthy_since = time.monotonic()
        self._state = "starting"               # starting | running | restarting | unavailable | disabled
        self._state_reason = ""
        self._restarts = 0                     # consecutive failed starts (drives backoff)
        self.restart_count = 0                 # total restarts after the first start (observability)
        self._started_once = False
        self._next_download_try = 0.0
        # path name -> {"source", "camera_id", "kind", "last_used"}
        self._paths: dict[str, dict] = {}
        # route key (path name / near-live key) -> last decision, for logs / heartbeat
        self._routes: dict[str, dict] = {}
        # path name -> monotonic time until which we don't try to add it again (it failed)
        self._failed: dict[str, float] = {}
        # path name -> {"source", "camera_id", "next_test", "last_used"}: cameras MediaMTX could
        # NOT get video from while the camera itself worked -> they stay direct until a retest passes
        self._pull_failed: dict[str, dict] = {}
        self._wanted: set[str] = set()         # camera paths the jobs need (from sync())
        self._active: set[str] = set()         # camera paths a running worker reads via MediaMTX
        self._name_locks: dict[str, threading.Lock] = {}  # one per path: add / remove never interleave
        self._api_fails = 0                    # health checks in a row the API missed
        self._nl_failed: dict[str, float] = {}  # camera path name -> monotonic time near-live stays direct
        self._stopping = False
        self._log_thread: Optional[threading.Thread] = None
        # Path names are an HMAC of the camera link with a random per-run key, so the
        # name shown in logs / heartbeat / dashboard can't be used to guess a password.
        self._name_key = os.urandom(16)

    # ------------------------------------------------------------------ binary
    def binary_path(self) -> Path:
        if self.binary_override:
            return Path(self.binary_override)
        return self.home / self.version / os_folder() / binary_name()

    def ensure_binary(self) -> bool:
        """True if the MediaMTX program is present (downloading it once if needed)."""
        path = self.binary_path()
        if path.is_file():
            return True
        if self._get_download is None:
            self._set_state("unavailable", f"MediaMTX not found at {path} and no download source")
            return False
        if time.monotonic() < self._next_download_try:
            return False
        self._next_download_try = time.monotonic() + DOWNLOAD_RETRY_S
        try:
            info = self._get_download(os_folder(), self.version)
            url, expected, archive = info["url"], info["sha256"].lower(), info.get("archive", "zip")
            dest_dir = path.parent
            dest_dir.mkdir(parents=True, exist_ok=True)
            tmp = dest_dir / f"download.{'zip' if archive == 'zip' else 'tar.gz'}"
            log.info("downloading MediaMTX %s for %s", self.version, os_folder())
            with self._http_get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            got = _sha256(tmp)
            if got != expected:
                tmp.unlink(missing_ok=True)
                raise ValueError(f"checksum mismatch (got {got[:12]}..., expected {expected[:12]}...)")
            self._extract(tmp, dest_dir, archive)
            tmp.unlink(missing_ok=True)
            if platform.system() != "Windows":
                os.chmod(path, 0o755)
            if not path.is_file():
                raise FileNotFoundError(f"{binary_name()} not found in the downloaded archive")
            log.info("MediaMTX %s installed at %s", self.version, path)
            return True
        except Exception as e:
            self._set_state("unavailable", f"download failed: {_clean(e)}")
            log.warning("MediaMTX download failed (%s) — cameras stay direct, retry in %ss", _clean(e), DOWNLOAD_RETRY_S)
            return False

    @staticmethod
    def _extract(archive_path: Path, dest: Path, kind: str) -> None:
        dest_resolved = dest.resolve()
        if kind == "zip":
            with zipfile.ZipFile(archive_path) as z:
                for name in z.namelist():
                    target = (dest / name).resolve()
                    if dest_resolved not in target.parents and target != dest_resolved:
                        raise ValueError(f"unsafe path in archive: {name}")
                z.extractall(dest)
        else:
            # No tarfile "filter=" argument: it doesn't exist on older Pythons (macOS'
            # built-in 3.9). Check every member ourselves: plain files/folders only,
            # all inside dest.
            with tarfile.open(archive_path) as t:
                members = t.getmembers()
                for m in members:
                    if not (m.isfile() or m.isdir()):
                        raise ValueError(f"unsupported entry in archive: {m.name}")
                    target = (dest / m.name).resolve()
                    if dest_resolved not in target.parents and target != dest_resolved:
                        raise ValueError(f"unsafe path in archive: {m.name}")
                t.extractall(dest, members=members)

    # ------------------------------------------------------------------ config + process
    def config_path(self) -> Path:
        return self.home / "mediamtx-agent.yml"

    def write_config(self) -> Path:
        """Device-only, minimal config. Cameras are added at runtime through the API."""
        lines = [
            "logLevel: info",
            "api: yes",
            f"apiAddress: 127.0.0.1:{self.api_port}",
            "rtsp: yes",
            f"rtspAddress: 127.0.0.1:{self.rtsp_port}",
            "rtspTransports: [tcp]",
            "rtmp: no",
            "hls: no",
            "webrtc: no",
            "srt: no",
            "moq: no",
            "paths: {}",
        ]
        p = self.config_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    def _kill_leftovers(self) -> None:
        """Stop a MediaMTX left behind by an earlier agent run (crash / hard kill). It would
        hold our ports: the new one would exit at once while the old one's API still
        answers, giving an endless restart loop. Only processes started with OUR config
        file are touched — never any other MediaMTX on the machine."""
        try:
            import psutil
        except ImportError:
            return
        ours = str(self.config_path().resolve()).lower()
        for p in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                if "mediamtx" not in (p.info["name"] or "").lower():
                    continue
                if self._proc is not None and p.pid == self._proc.pid:
                    continue
                args = [str(a).lower() for a in (p.info["cmdline"] or [])]
                if any(a == ours or a.replace("/", "\\") == ours.replace("/", "\\") for a in args):
                    log.warning("stopping leftover MediaMTX (pid %s) from an earlier run", p.pid)
                    p.kill()
                    p.wait(timeout=5)
            except Exception:
                continue

    def _roll_log(self) -> None:
        """Rename mediamtx.log to mediamtx.log.<date-time> -- the same kind of name the agent's
        own logs roll to, so the log shipper uploads each rolled file once and deletes it.
        Keeps at most LOG_KEEP_ROLLED rolled files locally (oldest removed first)."""
        try:
            if not self.log_path.exists() or self.log_path.stat().st_size == 0:
                return
            stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            target = self.log_path.with_name(f"{self.log_path.name}.{stamp}")
            n = 1
            while target.exists():
                target = self.log_path.with_name(f"{self.log_path.name}.{stamp}-{n}")
                n += 1
            self.log_path.rename(target)
            rolled = sorted(p for p in self.log_path.parent.glob(self.log_path.name + ".*")
                            if not p.name.endswith(".shipped"))
            for old in rolled[:-LOG_KEEP_ROLLED]:
                old.unlink(missing_ok=True)
        except OSError:
            pass

    def _pump_log(self, stream) -> None:
        """Copy MediaMTX's output into mediamtx.log (passwords / signatures removed), rolling
        the file when it gets big. It must keep READING even if writing fails: a full pipe
        would freeze MediaMTX."""
        f = None
        try:
            for raw in iter(stream.readline, b""):
                try:
                    if f is None:
                        f = open(self.log_path, "a", encoding="utf-8")
                    f.write(_clean(raw.decode("utf-8", errors="replace").rstrip("\r\n")) + "\n")
                    f.flush()
                    if f.tell() > LOG_ROTATE_BYTES:
                        f.close()
                        f = None
                        self._roll_log()
                except Exception:
                    f = None              # e.g. disk full: drop the line, keep draining the pipe
        except Exception:
            pass
        finally:
            try:
                if f is not None:
                    f.close()
                stream.close()
            except Exception:
                pass

    def _start_process(self) -> bool:
        if self._stopping:
            return False
        cfg_file = self.write_config()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._kill_leftovers()
        if self._api_ok():
            # Something that isn't our MediaMTX already answers on our API port: ours could not
            # start, and its answers would make us think it runs. Stay direct and say why.
            self._set_state("restarting", f"port {self.api_port} is already used by another program")
            return False
        if self._log_thread is not None:
            self._log_thread.join(timeout=2)   # the old process's output is fully written
        try:   # a fresh start keeps appending to a small log (a start/crash loop must not make
               # a new rolled file every minute); a big one is rolled first
            if self.log_path.stat().st_size > LOG_ROLL_AT_START_BYTES:
                self._roll_log()
        except OSError:
            pass
        extra = {}
        if platform.system() == "Windows":
            extra["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            self._proc = subprocess.Popen([str(self.binary_path()), str(cfg_file)],
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, **extra)
        except Exception as e:
            self._set_state("restarting", f"could not start MediaMTX: {e}")
            return False
        self._log_thread = threading.Thread(target=self._pump_log, args=(self._proc.stdout,),
                                            name="mediamtx-log", daemon=True)
        self._log_thread.start()
        if self._stopping:                     # agent shut down while we were starting it
            self._stop_process()
            return False
        for _ in range(50):                    # wait up to ~10 s for the API
            if self._proc is None or self._stopping:
                return False
            if self._proc.poll() is not None:
                self._set_state("restarting", f"MediaMTX exited at start (code {self._proc.returncode}), see {self.log_path}")
                return False
            if self._api_ok():
                return True
            time.sleep(0.2)
        # Stop it rather than leave it half-started: otherwise the next health check would
        # see it "running" without its cameras ever being re-added (readers -> missing links).
        self._stop_process()
        self._set_state("restarting", "MediaMTX API did not come up")
        return False

    def _stop_process(self) -> None:
        p = self._proc
        self._proc = None
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()

    def stop(self) -> None:
        """Agent shutdown: stop MediaMTX so it never outlives the agent. The flag is set FIRST,
        so a start that is half-way through stops the process it just launched."""
        self._stopping = True
        self._stop_process()
        if self._log_thread is not None:
            self._log_thread.join(timeout=2)

    # ------------------------------------------------------------------ API helpers
    def _api_ok(self) -> bool:
        try:
            r = requests.get(f"{self.api}/paths/list", timeout=2)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def _api_put_path(self, name: str, source: str) -> bool:
        """Add (or update) a camera path. Tries ADD_PATH_TRIES times, ADD_PATH_RETRY_S
        apart, so a one-second hiccup doesn't send a camera direct."""
        body = {"source": source, "rtspTransport": "tcp", "sourceOnDemand": True}
        for attempt in range(1, ADD_PATH_TRIES + 1):
            try:
                r = requests.post(f"{self.api}/config/paths/add/{name}", json=body, timeout=3)
                if r.status_code == 400 and "already exists" in r.text:
                    r = requests.post(f"{self.api}/config/paths/replace/{name}", json=body, timeout=3)
                if r.status_code == 200:
                    return True
                err = f"HTTP {r.status_code}: {_clean(r.text[:160])}"
                if 400 <= r.status_code < 500:
                    # MediaMTX refused this camera (e.g. a link it can't parse) — trying
                    # again in 1 s gives the same answer, so stop here.
                    log.warning("MediaMTX refused %s (%s) — this camera goes direct", name, err)
                    return False
            except requests.RequestException as e:
                err = type(e).__name__
            if attempt < ADD_PATH_TRIES:
                log.warning("MediaMTX: adding %s failed (%s) — try %d/%d, retrying in %ss",
                            name, err, attempt, ADD_PATH_TRIES, ADD_PATH_RETRY_S)
                time.sleep(ADD_PATH_RETRY_S)
            else:
                log.warning("MediaMTX: adding %s failed %d times (%s) — this camera goes direct",
                            name, ADD_PATH_TRIES, err)
        return False

    def _api_delete_path(self, name: str) -> None:
        try:
            requests.delete(f"{self.api}/config/paths/delete/{name}", timeout=3)
        except requests.RequestException:
            pass

    def _api_runtime(self) -> dict:
        """{path name: {"ready": bool, "readers": int}} from MediaMTX's runtime list ({} if unreadable)."""
        return self._api_runtime_or_none() or {}

    def _api_runtime_or_none(self) -> Optional[dict]:
        """Like _api_runtime, but None when the list couldn't be read -- so "couldn't ask" is
        never mistaken for "no video"."""
        try:
            r = requests.get(f"{self.api}/paths/list", params={"itemsPerPage": 1000}, timeout=2)
            if r.status_code != 200:
                return None
            items = r.json().get("items", [])
        except (requests.RequestException, ValueError, AttributeError):
            return None
        return {i["name"]: {"ready": bool(i.get("ready")), "readers": len(i.get("readers") or [])} for i in items}

    # ------------------------------------------------------------------ supervision
    def _set_state(self, state: str, reason: str = "") -> None:
        if (state, reason) != (self._state, self._state_reason):
            if state == "running":
                log.info("MediaMTX running (127.0.0.1:%s) — cameras go via MediaMTX", self.rtsp_port)
            else:
                log.warning("MediaMTX %s%s — cameras go direct", state, f": {reason}" if reason else "")
        healthy = state == "running"
        if healthy != self._healthy:
            self._healthy_since = time.monotonic()
        self._state, self._state_reason = state, reason
        self._healthy = healthy

    def mode_stable_for(self) -> float:
        """Seconds the current mode (MediaMTX vs direct) has held. The poller only moves
        RUNNING workers between MediaMTX and direct once a mode has held for a while, so a
        quick MediaMTX restart (readers reconnect by themselves) doesn't restart every worker."""
        return time.monotonic() - self._healthy_since

    def _reapply_paths(self) -> None:
        """After a (re)start MediaMTX has no cameras: add back every path we handed out.
        A path that can't be re-added is forgotten, so the next route() tries it fresh
        (3 tries, then direct) instead of handing out a link that doesn't exist."""
        with self._lock:
            items = list(self._paths.items())
        for name, p in items:
            p["not_ready_since"] = None        # fresh process: give readers time to reconnect
            if not self._api_put_path(name, p["source"]):
                log.warning("could not re-add %s after restart — readers of it will go direct", name)
                with self._lock:
                    self._paths.pop(name, None)

    def supervise_once(self) -> None:
        """One health check; (re)starts MediaMTX when needed. Called every HEALTH_INTERVAL_S."""
        if not self.enabled:
            self._set_state("disabled", "mediamtx.enabled is false in config.json")
            return
        if self._stopping:
            return
        alive = self._proc is not None and self._proc.poll() is None
        if alive and self._api_ok():
            self._api_fails = 0
            self._set_state("running")
            return
        if alive:
            # Process up but its API didn't answer. One late answer (busy Mac) is not a reason
            # to drop every camera: restart only after API_FAILS_BEFORE_RESTART misses in a row.
            self._api_fails += 1
            if self._api_fails < API_FAILS_BEFORE_RESTART:
                log.warning("MediaMTX API did not answer (%d/%d) — checking again before restarting",
                            self._api_fails, API_FAILS_BEFORE_RESTART)
                return
            log.warning("MediaMTX API did not answer %d times in a row — restarting MediaMTX", self._api_fails)
            self._stop_process()
        self._api_fails = 0
        if not self.ensure_binary():
            if self._healthy:  # it was running and has died, and can't be started now
                self._set_state("unavailable", "MediaMTX stopped and its program is missing")
            return
        if self._started_once:
            self.restart_count += 1
            self._set_state("restarting", f"restart #{self.restart_count}")
        if self._start_process():
            self._started_once = True
            self._restarts = 0
            self._reapply_paths()      # cameras back first, so no reader gets a missing link
            self._set_state("running")
        else:
            self._restarts += 1

    def run(self) -> None:
        backoff = HEALTH_INTERVAL_S
        while not self.stop_event.is_set():
            before = self._restarts
            try:
                self.supervise_once()
            except Exception as e:  # never let the supervisor die
                log.exception("MediaMTX supervisor error: %s", e)
            failed = self._restarts > before
            backoff = min(MAX_RESTART_BACKOFF_S, backoff * 2) if failed else HEALTH_INTERVAL_S
            self.stop_event.wait(backoff)
        self._stop_process()

    # ------------------------------------------------------------------ routing
    def is_healthy(self) -> bool:
        return self._healthy

    def _path_name(self, url: str, camera_id: Optional[str] = None) -> str:
        """Named after the camera LINK, not the camera id: the cloud's snapshot request
        carries only the link, so naming by link makes models, heatmap, live view and
        snapshots of the same camera share ONE path (= one NVR connection).
        A changed link (camera / NVR / channel edited) gives a new name."""
        return PREFIX_CAMERA + hmac.new(self._name_key, url.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

    def _record_route(self, key: str, method: str, reason: str, kind: str, camera_id: Optional[str]) -> None:
        prev = self._routes.get(key)
        label = camera_id or (prev or {}).get("camera_id")
        if prev is None or prev["method"] != method:
            who = f"camera {label}" if label else f"link {key}"
            if method == "mediamtx":
                log.info("%s: via MediaMTX (%s)", who, key)
            else:
                log.info("%s: direct (%s)", who, reason)
        kinds = set((prev or {}).get("kinds", [])) | {kind}
        self._routes[key] = {"method": method, "reason": reason, "kinds": sorted(kinds),
                             "camera_id": label, "at": time.time()}

    def route(self, url: str, camera_id: Optional[str] = None, kind: str = "reader") -> tuple[str, str]:
        """Return (link to open, "mediamtx" | "direct"). Never raises."""
        if not url:
            return url, "direct"
        key = self._path_name(url)
        if not url.lower().startswith(("rtsp://", "rtsps://")):
            self._record_route(key, "direct", "not an RTSP link", kind, camera_id)
            return url, "direct"
        if not self._healthy:
            self._record_route(key, "direct", f"MediaMTX {self._state}", kind, camera_id)
            return url, "direct"
        name = key
        now = time.time()
        with self._lock:
            pf = self._pull_failed.get(name)
            if pf is not None:
                pf["last_used"] = now
            cur = self._paths.get(name)
            if cur is not None:
                cur["last_used"] = now
                if kind == "live":
                    cur["live_at"] = now
                if camera_id and not cur.get("camera_id"):
                    cur["camera_id"] = camera_id
        if pf is not None:
            self._record_route(key, "direct", "MediaMTX could not get video from this camera (direct works) — "
                               "MediaMTX is tried again later", kind, camera_id)
            return url, "direct"
        if cur is None:
            # The API call (with its quick retries) runs OUTSIDE the main lock so one slow
            # camera never blocks live view / snapshots / other cameras. The per-camera lock
            # makes add and remove of the SAME camera take turns (no half-removed path).
            with self._name_lock(name):
                with self._lock:
                    cur = self._paths.get(name)
                if cur is None:
                    if time.monotonic() < self._failed.get(name, 0):
                        self._record_route(key, "direct", "MediaMTX refused this camera (retrying soon)", kind, camera_id)
                        return url, "direct"
                    if not self._api_put_path(name, url):
                        self._failed[name] = time.monotonic() + FAILED_ADD_RETRY_S
                        self._record_route(key, "direct", "could not add camera to MediaMTX", kind, camera_id)
                        return url, "direct"
                    self._failed.pop(name, None)
                    with self._lock:
                        self._paths.setdefault(name, {"source": url, "camera_id": camera_id, "kind": kind,
                                                      "last_used": now, "live_at": now if kind == "live" else 0})
        local = f"rtsp://127.0.0.1:{self.rtsp_port}/{name}"
        self._record_route(key, "mediamtx", "", kind, camera_id)
        return local, "mediamtx"

    def note_near_live_failed(self, camera_url: str) -> None:
        """Near-live through MediaMTX didn't work for this camera: its near-live goes direct
        (as before MediaMTX) for NEAR_LIVE_FAILED_S, so later snapshots don't waste time on it."""
        self._nl_failed[self._path_name(camera_url)] = time.monotonic() + NEAR_LIVE_FAILED_S
        log.warning("near-live via MediaMTX failed for %s — its near-live goes direct for %d min",
                    self._path_name(camera_url), NEAR_LIVE_FAILED_S // 60)

    def route_near_live(self, near_live_url: str, camera_id: str,
                        camera_url: Optional[str] = None) -> tuple[str, str, Optional[str]]:
        """Fresh MediaMTX path for one near-live viewing session.
        camera_url: the camera's normal link (to remember near-live failures per camera).
        Returns (link to open, method, session path name to release later or None)."""
        key = f"{PREFIX_NEAR_LIVE}{''.join(ch for ch in str(camera_id) if ch.isalnum() or ch == '-')[:48]}"
        if not self._healthy or not near_live_url.lower().startswith(("rtsp://", "rtsps://")):
            self._record_route(key, "direct", f"MediaMTX {self._state}" if not self._healthy else "not an RTSP link",
                               "near-live", camera_id)
            return near_live_url, "direct", None
        if camera_url and time.monotonic() < self._nl_failed.get(self._path_name(camera_url), 0):
            self._record_route(key, "direct", "near-live via MediaMTX failed earlier for this camera",
                               "near-live", camera_id)
            return near_live_url, "direct", None
        # unique per session: two sessions can start in the same millisecond (e.g. the
        # Mac page asks for every tile's snapshot at once)
        name = f"{key}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
        if not self._api_put_path(name, near_live_url):  # outside the lock (see route())
            self._record_route(key, "direct", "could not add near-live session", "near-live", camera_id)
            return near_live_url, "direct", None
        with self._lock:
            self._paths[name] = {"source": near_live_url, "camera_id": camera_id, "kind": "near-live", "last_used": time.time()}
        self._record_route(key, "mediamtx", "", "near-live", camera_id)
        self._routes[key]["session"] = name
        return f"rtsp://127.0.0.1:{self.rtsp_port}/{name}", "mediamtx", name

    def release(self, path_name: Optional[str]) -> None:
        """End a near-live session (removes its MediaMTX path)."""
        if not path_name:
            return
        with self._lock:
            self._paths.pop(path_name, None)
        self._api_delete_path(path_name)

    def _name_lock(self, name: str) -> threading.Lock:
        with self._lock:
            lk = self._name_locks.get(name)
            if lk is None:
                lk = self._name_locks[name] = threading.Lock()
            return lk

    def sync(self, wanted_names: set[str], active_names: Optional[set[str]] = None) -> None:
        """Remove camera paths nobody needs any more (camera removed / link changed).
        Near-live sessions are released explicitly; snapshot-only paths get a grace period.
        wanted_names: camera paths the jobs need. active_names: paths a RUNNING worker reads
        through MediaMTX (used by the per-camera video check)."""
        with self._lock:
            self._wanted = set(wanted_names)
            if active_names is not None:
                self._active = set(active_names)
        if not self._healthy:
            return  # can't see readers while MediaMTX is down; tidy up once it's back
        now = time.time()
        runtime = self._api_runtime()
        gone = []
        with self._lock:
            for name, p in list(self._paths.items()):
                if p["kind"] == "near-live" or name in wanted_names:
                    continue
                if runtime.get(name, {}).get("readers", 0) > 0:
                    p["last_used"] = now   # someone is reading it right now (e.g. live view only)
                    continue
                if now - p.get("last_used", 0) < UNUSED_PATH_GRACE_S:
                    continue
                self._paths.pop(name, None)
                gone.append(name)
            # forget old decisions about cameras nobody has used for a day
            for k, r in list(self._routes.items()):
                if now - r["at"] > 86400 and k not in self._paths:
                    self._routes.pop(k, None)
        for name in gone:  # API calls outside the main lock
            with self._name_lock(name):
                with self._lock:
                    if name in self._paths:
                        continue           # someone started using it again meanwhile: keep it
                self._api_delete_path(name)
            log.info("MediaMTX: removed unused camera path %s", name)

    # ------------------------------------------------------------------ per-camera video check
    def _can_open(self, url: str, timeout_s: float = SOURCE_TEST_TIMEOUT_S) -> Optional[bool]:
        """True if a video packet can be read from url within timeout_s, False if not,
        None if this can't be tested here (PyAV missing). Never hangs past timeout_s + 5 s."""
        try:
            import av  # noqa: F401  (same library the live view uses)
        except Exception:
            return None
        out: dict = {}

        def _try() -> None:
            c = None
            try:
                us = str(int(timeout_s * 1_000_000))
                c = av.open(url, options={"rtsp_transport": "tcp", "stimeout": us, "timeout": us, "rw_timeout": us},
                            timeout=(timeout_s, timeout_s))
                v = next((s for s in c.streams if s.type == "video"), None)
                if v is None:
                    out["ok"] = False
                    return
                for _pkt in c.demux(v):
                    out["ok"] = True
                    return
                out["ok"] = False
            except Exception as e:
                out["ok"] = False
                out["err"] = type(e).__name__
            finally:
                try:
                    if c is not None:
                        c.close()
                except Exception:
                    pass

        t = threading.Thread(target=_try, name="mediamtx-test", daemon=True)
        t.start()
        t.join(timeout_s + 5)
        return bool(out.get("ok"))

    def _mark_pull_failed(self, name: str, p: dict) -> None:
        with self._name_lock(name):
            with self._lock:
                self._paths.pop(name, None)
                self._pull_failed[name] = {"source": p["source"], "camera_id": p.get("camera_id"),
                                           "next_test": time.time() + PULL_FAILED_RETRY_S, "last_used": time.time()}
            self._api_delete_path(name)
        who = f"camera {p.get('camera_id')}" if p.get("camera_id") else f"link {name}"
        log.warning("%s: MediaMTX could not get video but the camera works direct — this camera goes "
                    "DIRECT; MediaMTX is tried again in %d min (%s)", who, PULL_FAILED_RETRY_S // 60, name)

    def check_sources_once(self) -> None:
        """MediaMTX may ACCEPT a camera yet be unable to pull its video (a recorder model it
        doesn't understand, a slow start...). For each camera in use whose video hasn't been
        ready for NOT_READY_CHECK_S, test both ways:
          * MediaMTX link works   -> fine (just slow to start), nothing changes
          * both fail             -> the camera itself is off: nothing changes (direct wouldn't
                                     help; the worker keeps its own 12 h offline countdown)
          * only direct works     -> this camera goes direct; MediaMTX is tried again later.
        Also re-tests cameras that went direct and moves them back once MediaMTX works."""
        if not self._healthy or self._stopping:
            return
        runtime = self._api_runtime_or_none()
        if runtime is None:
            return
        now = time.time()
        with self._lock:
            items = [(n, p) for n, p in self._paths.items() if p["kind"] != "near-live"]
            active = set(self._active)
        for name, p in items:
            r = runtime.get(name)
            if r is None:
                continue
            if r["ready"]:
                p["not_ready_since"] = None
                continue
            in_use = name in active or now - p.get("live_at", 0) < LIVE_DEMAND_S
            if not in_use:
                p["not_ready_since"] = None
                continue
            since = p.get("not_ready_since") or now
            p["not_ready_since"] = since
            if now - since < NOT_READY_CHECK_S or now < p.get("next_test", 0):
                continue
            p["next_test"] = now + SOURCE_RECHECK_S
            local = f"rtsp://127.0.0.1:{self.rtsp_port}/{name}"
            restarts_before = self.restart_count
            via_mtx = self._can_open(local)
            if via_mtx is None or via_mtx:
                log.info("MediaMTX video check %s: OK via MediaMTX (it was only slow)", name)
                continue
            direct = self._can_open(p["source"])
            if not direct:
                log.info("MediaMTX video check %s: camera not reachable either way — staying on MediaMTX", name)
                continue
            if not self._healthy or self.restart_count != restarts_before or not self._api_ok():
                # MediaMTX itself went down / restarted during the test: that's not this
                # camera's fault (the supervisor handles it) -- test again later.
                p["next_test"] = 0
                continue
            self._mark_pull_failed(name, p)
        self._retest_pull_failed(now)

    def _retest_pull_failed(self, now: float) -> None:
        with self._lock:
            due = [(n, e) for n, e in self._pull_failed.items() if now >= e["next_test"]]
            wanted = set(self._wanted)
        for name, e in due:
            if name not in wanted and now - e["last_used"] > UNUSED_PATH_GRACE_S:
                with self._lock:
                    self._pull_failed.pop(name, None)   # nobody uses this camera any more
                continue
            e["next_test"] = now + PULL_FAILED_RETRY_S
            with self._name_lock(name):
                ok = self._api_put_path(name, e["source"]) and \
                    bool(self._can_open(f"rtsp://127.0.0.1:{self.rtsp_port}/{name}"))
                if ok:
                    with self._lock:
                        self._pull_failed.pop(name, None)
                        self._paths[name] = {"source": e["source"], "camera_id": e.get("camera_id"),
                                             "kind": "model", "last_used": time.time(), "live_at": 0}
                else:
                    self._api_delete_path(name)
            if ok:
                log.info("MediaMTX can now get video from %s — it goes back via MediaMTX", name)
            else:
                log.info("MediaMTX still can't get video from %s — staying direct, next try in %d min",
                         name, PULL_FAILED_RETRY_S // 60)

    def run_source_checks(self) -> None:
        while not self.stop_event.wait(SOURCE_CHECK_INTERVAL_S):
            if self._stopping:
                return
            try:
                self.check_sources_once()
            except Exception as e:  # never let the checker die
                log.exception("MediaMTX video check error: %s", e)

    def path_name_for(self, url: str, camera_id: Optional[str] = None) -> str:
        return self._path_name(url, camera_id)

    # ------------------------------------------------------------------ observability
    def status(self) -> dict:
        """Snapshot for logs / heartbeat: overall mode + per-camera method and readers.
        Only cameras still in use (path present, or a direct route seen in the last 10 min)."""
        runtime = self._api_runtime() if self._healthy else {}
        now = time.time()
        cams = []
        for key, r in sorted(list(self._routes.items())):
            if r["method"] == "mediamtx" and not self._healthy:
                # MediaMTX is down: every reader is on the direct link right now
                cams.append({"camera_id": r.get("camera_id"), "path": key, "method": "direct", "uses": r["kinds"],
                             "reason": f"MediaMTX {self._state}"})
            elif r["method"] == "mediamtx":
                path = r.get("session") if key.startswith(PREFIX_NEAR_LIVE) else key
                if path not in self._paths:
                    continue  # released / removed
                rt = runtime.get(path, {})
                cams.append({"camera_id": r.get("camera_id"), "path": path, "method": "mediamtx", "uses": r["kinds"],
                             "readers": rt.get("readers", 0), "source_ready": rt.get("ready", False)})
            elif now - r["at"] < 600:
                cams.append({"camera_id": r.get("camera_id"), "path": key, "method": "direct", "uses": r["kinds"],
                             "reason": r["reason"]})
        return {
            "mode": "mediamtx" if self._healthy else "direct",
            "state": self._state,
            "reason": self._state_reason,
            "version": self.version,
            "restarts": self.restart_count,
            "cameras": cams,
        }


_manager: Optional[MediaMTXManager] = None


def get_manager() -> Optional[MediaMTXManager]:
    return _manager


def start_mediamtx(cfg: dict, stop_event: threading.Event,
                   get_download: Optional[Callable[[str, str], dict]] = None) -> MediaMTXManager:
    """Create the process-wide manager and its supervisor thread."""
    global _manager
    _manager = MediaMTXManager(cfg, stop_event, get_download=get_download)
    # Start right away when the program is already on disk, so readers can use MediaMTX
    # from the first job poll. A first-time download happens in the background thread
    # instead, so a slow or unreachable cloud never delays the rest of the agent.
    if _manager.enabled and _manager.binary_path().is_file():
        try:
            _manager.supervise_once()
        except Exception as e:
            log.exception("MediaMTX first start failed: %s", e)
    threading.Thread(target=_manager.run, name="mediamtx", daemon=True).start()
    threading.Thread(target=_manager.run_source_checks, name="mediamtx-check", daemon=True).start()
    return _manager


def route(url: str, camera_id: Optional[str] = None, kind: str = "reader") -> tuple[str, str]:
    """Module-level helper: direct when no manager is running."""
    m = _manager
    if m is None:
        return url, "direct"
    return m.route(url, camera_id, kind)
