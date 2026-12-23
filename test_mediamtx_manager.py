"""Unit tests for mediamtx_manager decisions that don't need the MediaMTX program.
(The live proof with the real program + a fake NVR lives outside the repo.)"""
import io
import threading

import mediamtx_manager as mm


def _mgr(tmp_path):
    m = mm.MediaMTXManager({"log_dir": str(tmp_path), "mediamtx": {"home": str(tmp_path)}}, threading.Event())
    m._healthy = True
    m._state = "running"
    return m


def _add(m, url, kind="model"):
    name = m.path_name_for(url)
    m._paths[name] = {"source": url, "camera_id": "c", "kind": kind, "last_used": 0, "live_at": 0}
    return name


def test_clean_hides_passwords_and_signatures():
    out = mm._clean("source rtsp://admin:p@ss@10.0.0.5:554/x and https://s3/x.zip?X-Amz-Signature=abc")
    assert "p@ss" not in out and "abc" not in out


def test_only_direct_works_sends_camera_direct(tmp_path, monkeypatch):
    m = _mgr(tmp_path)
    url = "rtsp://u:p@10.0.0.5/ch1"
    name = _add(m, url)
    m._active = {name}
    monkeypatch.setattr(mm, "NOT_READY_CHECK_S", 0)
    monkeypatch.setattr(m, "_api_runtime_or_none", lambda: {name: {"ready": False, "readers": 0}})
    monkeypatch.setattr(m, "_api_delete_path", lambda n: None)
    monkeypatch.setattr(m, "_api_ok", lambda: True)
    tested = []
    monkeypatch.setattr(m, "_can_open", lambda u, t=0: tested.append(u) or (u == url))
    m.check_sources_once()          # starts the "no video since" clock
    m.check_sources_once()
    assert tested == [f"rtsp://127.0.0.1:{m.rtsp_port}/{name}", url]
    assert name in m._pull_failed and name not in m._paths
    assert m.route(url) == (url, "direct")


def test_mediamtx_restart_during_check_does_not_blame_camera(tmp_path, monkeypatch):
    m = _mgr(tmp_path)
    url = "rtsp://10.0.0.4/ch1"
    name = _add(m, url)
    m._active = {name}
    monkeypatch.setattr(mm, "NOT_READY_CHECK_S", 0)
    monkeypatch.setattr(m, "_api_runtime_or_none", lambda: {name: {"ready": False, "readers": 0}})
    monkeypatch.setattr(m, "_api_ok", lambda: True)

    def can_open(u, t=0):
        if u != url:
            m.restart_count += 1     # MediaMTX restarted while we were testing it
            return False
        return True
    monkeypatch.setattr(m, "_can_open", can_open)
    m.check_sources_once()
    m.check_sources_once()
    assert name in m._paths and name not in m._pull_failed


def test_camera_dead_both_ways_stays_on_mediamtx(tmp_path, monkeypatch):
    m = _mgr(tmp_path)
    name = _add(m, "rtsp://10.0.0.6/ch1")
    m._active = {name}
    monkeypatch.setattr(mm, "NOT_READY_CHECK_S", 0)
    monkeypatch.setattr(m, "_api_runtime_or_none", lambda: {name: {"ready": False, "readers": 0}})
    monkeypatch.setattr(m, "_can_open", lambda u, t=0: False)
    m.check_sources_once()
    m.check_sources_once()
    assert name in m._paths and name not in m._pull_failed


def test_idle_or_ready_camera_is_never_tested(tmp_path, monkeypatch):
    m = _mgr(tmp_path)
    idle = _add(m, "rtsp://10.0.0.7/ch1")
    busy = _add(m, "rtsp://10.0.0.8/ch1")
    m._active = {busy}
    monkeypatch.setattr(mm, "NOT_READY_CHECK_S", 0)
    monkeypatch.setattr(m, "_api_runtime_or_none", lambda: {idle: {"ready": False, "readers": 0},
                                                            busy: {"ready": True, "readers": 3}})
    monkeypatch.setattr(m, "_can_open", lambda u, t=0: (_ for _ in ()).throw(AssertionError("tested")))
    m.check_sources_once()
    m.check_sources_once()


def test_unreadable_runtime_list_never_counts_as_no_video(tmp_path, monkeypatch):
    m = _mgr(tmp_path)
    name = _add(m, "rtsp://10.0.0.9/ch1")
    m._active = {name}
    monkeypatch.setattr(mm, "NOT_READY_CHECK_S", 0)
    monkeypatch.setattr(m, "_api_runtime_or_none", lambda: None)
    monkeypatch.setattr(m, "_can_open", lambda u, t=0: (_ for _ in ()).throw(AssertionError("tested")))
    m.check_sources_once()
    m.check_sources_once()


def test_health_needs_three_misses_before_restart(tmp_path, monkeypatch):
    m = _mgr(tmp_path)

    class Alive:
        def poll(self):
            return None
    m._proc = Alive()
    stopped = []
    monkeypatch.setattr(m, "_api_ok", lambda: False)
    monkeypatch.setattr(m, "_stop_process", lambda: stopped.append(1))
    monkeypatch.setattr(m, "ensure_binary", lambda: False)
    m.supervise_once()
    m.supervise_once()
    assert stopped == [] and m.is_healthy()
    m.supervise_once()
    assert stopped == [1]


def test_log_pump_cleans_rolls_and_keeps_draining(tmp_path, monkeypatch):
    m = _mgr(tmp_path)
    monkeypatch.setattr(mm, "LOG_ROTATE_BYTES", 200)
    lines = b"".join(b"INF [path x] source rtsp://admin:SECRET@1.2.3.4/x line %d\n" % i for i in range(60))
    m._pump_log(io.BytesIO(lines))
    files = [m.log_path, *tmp_path.glob("mediamtx.log.*")]
    text = "".join(f.read_text(encoding="utf-8") for f in files if f.exists())
    assert "SECRET" not in text
    rolled = list(tmp_path.glob("mediamtx.log.*"))
    assert 1 <= len(rolled) <= mm.LOG_KEEP_ROLLED


def test_near_live_failure_is_remembered_per_camera(tmp_path):
    m = _mgr(tmp_path)
    cam = "rtsp://10.0.0.5/Streaming/Channels/101"
    m.note_near_live_failed(cam)
    nl = "rtsp://10.0.0.5/Streaming/tracks/101?starttime=20261222T000000Z"
    assert m.route_near_live(nl, "c1", camera_url=cam) == (nl, "direct", None)


def test_stop_flag_blocks_new_start(tmp_path):
    m = _mgr(tmp_path)
    m.stop()
    assert m._start_process() is False and m._proc is None
