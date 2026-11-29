"""EGL renderer preflight (sim/egl_check.py). The fake runner replays kyoto's matrix from 2026-11-28: device 0 hangs
(failed GPU 0), 1 and 2 raise dm_control's headless-EGL ImportError, 3 renders. Real child processes are used for
the timeout and for the render path (macOS: the repo's CPU renderer stands in for EGL)."""

import sys
import time

import pytest

from robocurate.sim import egl_check as E

VISIBLE = ["2e:00.0"]  # GPU 1 on kyoto (nvidia-smi 00000000:2E:00.0, normalized)
NV = {"vendor": "NVIDIA Corporation", "renderer": "NVIDIA RTX A6000/PCIe/SSE2", "fps": 900.0}
MESA = {"vendor": "Mesa", "renderer": "llvmpipe (LLVM 15.0.7, 256 bits)", "fps": 40.0}
HEADLESS = "ImportError: Cannot initialize a headless EGL display."


def fake_runner(render: dict, devices: list[dict] | None = None, calls: list | None = None):
    """render: device id (str, or None for unset) -> 'hang' | error string | dict of GL strings."""
    def run(code, env, timeout):
        if code is E._ENUM_CHILD:
            return {"devices": devices or []}, False, ""
        dev = env.get("MUJOCO_EGL_DEVICE_ID")
        if calls is not None:
            calls.append(dev)
        r = render.get(dev, f"RuntimeError: MUJOCO_EGL_DEVICE_ID must be an integer between 0 and {len(render) - 1}")
        if r == "hang":
            return None, True, ""
        if isinstance(r, str):
            return {"ok": False, "error": r}, False, ""
        return {"ok": True, **r}, False, ""
    return run


KYOTO_DEVICES = [{"extensions": "EGL_NV_device_cuda EGL_EXT_device_drm", "pci": "0000:2d:00.0"},
                 {"extensions": "EGL_EXT_device_drm", "pci": "0000:2d:00.0"},
                 {"extensions": "EGL_EXT_device_drm", "pci": "0000:2e:00.0"},
                 {"extensions": "EGL_NV_device_cuda EGL_EXT_device_drm", "pci": "0000:2e:00.0"}]


def test_kyoto_configured_device_fails_and_scan_recommends_the_gpu1_device():
    calls = []
    run = fake_runner({"1": HEADLESS, "0": "hang", "2": HEADLESS, "3": NV}, KYOTO_DEVICES, calls)
    with pytest.raises(E.EGLCheckError) as ei:
        E.preflight({"MUJOCO_EGL_DEVICE_ID": "1", "MUJOCO_GL": "egl"}, runner=run, visible=VISIBLE)
    msg = str(ei.value)
    assert "MUJOCO_EGL_DEVICE_ID=0: HANG" in msg and "Cannot initialize a headless EGL display" in msg
    assert "export MUJOCO_EGL_DEVICE_ID=3" in msg and "pci 0000:2e:00.0" in msg
    assert calls == ["1", "0", "1", "2", "3"]  # configured first, then every enumerated device


def test_configured_nvidia_device_on_the_visible_gpu_passes():
    run = fake_runner({"3": NV}, KYOTO_DEVICES)
    r = E.preflight({"MUJOCO_EGL_DEVICE_ID": "3"}, runner=run, visible=VISIBLE)
    assert r["egl_device_id"] == "3" and r["pci"] == "0000:2e:00.0" and r["pci_verified"]
    assert r["renderer"].startswith("NVIDIA") and r["n_egl_devices"] == 4


def test_nvidia_renderer_on_another_gpu_is_refused():
    """Rendering on a GPU other than the training one would load someone else's card (shared hosts)."""
    devices = [{"pci": "0000:2d:00.0"}, {"pci": "0000:2e:00.0"}]
    run = fake_runner({"0": NV, "1": NV}, devices)
    with pytest.raises(E.EGLCheckError, match="MUJOCO_EGL_DEVICE_ID=1`"):
        E.preflight({"MUJOCO_EGL_DEVICE_ID": "0"}, runner=run, visible=VISIBLE)


def test_software_renderer_only_is_refused_and_says_task_b_is_unaffected():
    devices = [{}, {"extensions": "EGL_MESA_device_software"}]
    run = fake_runner({"0": "hang", "1": MESA}, devices)
    with pytest.raises(E.EGLCheckError) as ei:
        E.preflight({"MUJOCO_EGL_DEVICE_ID": "1"}, runner=run, visible=VISIBLE)
    msg = str(ei.value)
    assert "no EGL device renders on an NVIDIA GPU" in msg and "llvmpipe" in msg
    assert "Task B (PushT)" in msg and "export MUJOCO_EGL_DEVICE_ID" not in msg


def test_unset_device_passes_on_nvidia_without_pci_check():
    r = E.preflight({}, runner=fake_runner({None: NV}, [{}]), visible=VISIBLE)
    assert r["egl_device_id"] is None and not r["pci_verified"]


def test_scan_without_enumeration_stops_at_dm_controls_range_error():
    calls = []
    probes = E.scan({}, runner=fake_runner({"0": HEADLESS, "1": NV}, [], calls))
    assert [p.device_id for p in probes] == ["0", "1"] and calls == ["0", "1", "2"]


def test_run_child_kills_a_hung_child_within_the_timeout():
    t = time.time()
    res, timed_out, _ = E.run_child("import time; time.sleep(60)", {}, timeout=1.0)
    assert timed_out and res is None and time.time() - t < 15


def test_run_child_reports_a_crash_without_json():
    p = E.probe_device("0", runner=lambda c, e, t: E.run_child("import os; os._exit(3)", e, t))
    assert not p.ok and p.error.startswith("crashed")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS CPU renderer stands in for EGL")
def test_render_child_reads_gl_strings_through_dm_control(monkeypatch):
    """The real probe code (dm_control Physics, make_current, glGetString, timed renders), with the repo's CPU
    renderer installed in place of EGL, which macOS does not have."""
    import os

    env = dict(os.environ, MUJOCO_GL="disable")
    env.pop("PYOPENGL_PLATFORM", None)
    pre = "from robocurate.sim import cpu_render; cpu_render.install()\n"
    res, timed_out, tail = E.run_child(pre + E._RENDER_CHILD, env, 120)
    assert not timed_out and res is not None, tail
    assert res["ok"] and res["renderer"] and res["fps"] > 0
    p = E.DeviceProbe("0", True, res["vendor"], res["renderer"], res["fps"])
    assert not p.nvidia and not E.is_good(p, VISIBLE)


# -- callers ----------------------------------------------------------------------------------------------------


def test_m0_check_egl_skips_non_egl_tasks_and_stops_before_training():
    from robocurate.launch.m0 import KitError, check_egl

    logs = []
    assert check_egl("pusht", logs.append, {"MUJOCO_GL": "egl"}, preflight=lambda e: 1 / 0) is None
    assert check_egl("aloha", logs.append, {"MUJOCO_GL": "osmesa"}, preflight=lambda e: 1 / 0) is None

    def bad(env):
        raise E.EGLCheckError("EGL preflight FAILED ...")
    with pytest.raises(KitError, match="No training was started"):
        check_egl("aloha", logs.append, {"MUJOCO_GL": "egl"}, preflight=bad)
    r = check_egl("aloha", logs.append, {"MUJOCO_GL": "egl"}, preflight=lambda e: {"renderer": "NVIDIA"})
    assert r == {"renderer": "NVIDIA"} and "preflight OK" in logs[-1]


def test_cli_preflight_waits_for_a_free_gpu_and_refuses_a_bad_renderer(monkeypatch):
    from robocurate import cli
    from robocurate.runs import gpu
    from robocurate.runs.backends.local import LocalBackendRefused

    called = []
    monkeypatch.setattr(E, "preflight", lambda env: called.append(1) or (_ for _ in ()).throw(E.EGLCheckError("x")))

    def busy():
        raise gpu.GPUBusy("other user at 40%")
    monkeypatch.setattr(gpu, "check_free", busy)
    assert cli._egl_preflight("aloha", {"MUJOCO_GL": "egl"}) is None and not called  # no GPU work on a busy GPU
    monkeypatch.setattr(gpu, "check_free", lambda: None)
    assert cli._egl_preflight("pusht", {"MUJOCO_GL": "egl"}) is None and not called
    with pytest.raises(LocalBackendRefused):
        cli._egl_preflight("aloha", {"MUJOCO_GL": "egl"})
    assert called == [1]
