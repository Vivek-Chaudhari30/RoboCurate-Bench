"""EGL renderer preflight for the MuJoCo / dm_control task (Task A, ALOHA).

Why (kyoto, 2026-11-28): M0 Task A trained its 500-step smoke run on GPU 1 and only then died in lerobot-eval,
because dm_control could not open the EGL device: MUJOCO_EGL_DEVICE_ID=0 hung (the failed GPU 0), 1 and 2 raised
"Cannot initialize a headless EGL display". This module probes the EGL device that lerobot-eval will use, in a child
process with a timeout, BEFORE training starts, and passes only an NVIDIA hardware renderer (on the visible GPU when
the device's PCI address is known). A software renderer (Mesa llvmpipe) does render, but much slower, which would
distort M0's eval timings (stage d), the per-run cost and the step cap, and its pixels are not guaranteed to match.

Device selection is dm_control's own (dm_control/_render/pyopengl/egl_renderer.py:43-70): MUJOCO_EGL_DEVICE_ID
indexes eglQueryDevicesEXT(); unset, the first device that initializes is used. The probe imports dm_control with
the same environment, so it exercises exactly that code. PushT (Task B) renders with pygame
(gym_pusht/envs/pusht.py:12), not EGL, so only EGL_ENV_TYPES are checked.

  python -m robocurate.sim.egl_check            # check the configured device; on failure scan all and recommend one
  python -m robocurate.sim.egl_check --scan     # table of every EGL device
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

EGL_ENV_TYPES = frozenset({"aloha"})  # dm_control / MuJoCo rendering; pusht renders with pygame
MARK = "@@EGLCHECK@@"
TIMEOUT_S = 90.0
EGL_DRM_DEVICE_FILE_EXT = 0x3233  # EGL_EXT_device_drm

_RENDER_CHILD = f"MARK = {MARK!r}\n" + r"""
import json, os, time
N = 20
XML = '<mujoco><worldbody><light pos="0 0 3"/><geom type="box" size="1 1 .1"/></worldbody></mujoco>'
out = {"ok": False}
try:
    from dm_control import mujoco as dm
    from OpenGL import GL
    p = dm.Physics.from_xml_string(XML)
    p.render(48, 64)
    with p.contexts.gl.make_current() as ctx:
        out["vendor"] = ctx.call(GL.glGetString, GL.GL_VENDOR).decode()
        out["renderer"] = ctx.call(GL.glGetString, GL.GL_RENDERER).decode()
    t = time.time()
    for _ in range(N):
        p.render(480, 640)
    out["fps"] = N / max(time.time() - t, 1e-9)
    out["ok"] = True
except BaseException as e:
    out["error"] = f"{type(e).__name__}: {e}"
print(MARK + json.dumps(out), flush=True)
"""

# Device list without initializing any display (eglQueryDevicesEXT and eglQueryDeviceStringEXT only), so a dead GPU
# cannot hang it the way eglInitialize does. Same max_devices (10) and order as dm_control's egl_ext.py:59.
_ENUM_CHILD = f"MARK, DRM = {MARK!r}, {EGL_DRM_DEVICE_FILE_EXT}\n" + r"""
import ctypes, json, os
out = {"devices": []}
try:
    from OpenGL import EGL
    q = ctypes.CFUNCTYPE(EGL.EGLBoolean, EGL.EGLint, ctypes.POINTER(EGL.EGLDeviceEXT), ctypes.POINTER(EGL.EGLint))(
        EGL.eglGetProcAddress("eglQueryDevicesEXT"))
    devs, n = (EGL.EGLDeviceEXT * 10)(), EGL.EGLint()
    if not q(10, devs, ctypes.byref(n)):
        raise RuntimeError("eglQueryDevicesEXT failed")
    try:
        qs = ctypes.CFUNCTYPE(ctypes.c_char_p, EGL.EGLDeviceEXT, EGL.EGLint)(
            EGL.eglGetProcAddress("eglQueryDeviceStringEXT"))
    except Exception:
        qs = None
    for d in devs[: n.value]:
        info = {}
        if qs is not None:
            ext = qs(d, EGL.EGL_EXTENSIONS) or b""
            info["extensions"] = ext.decode()
            if b"EGL_EXT_device_drm" in ext:
                drm = qs(d, DRM)
                if drm:
                    info["drm"] = drm.decode()
                    link = "/sys/class/drm/" + os.path.basename(info["drm"]) + "/device"
                    if os.path.exists(link):
                        info["pci"] = os.path.basename(os.path.realpath(link))
        out["devices"].append(info)
except BaseException as e:
    out["error"] = f"{type(e).__name__}: {e}"
print(MARK + json.dumps(out), flush=True)
"""


class EGLCheckError(RuntimeError):
    pass


@dataclass
class DeviceProbe:
    device_id: str | None  # MUJOCO_EGL_DEVICE_ID used ("" / None: unset, dm_control picks)
    ok: bool
    vendor: str = ""
    renderer: str = ""
    fps: float | None = None
    error: str = ""
    timed_out: bool = False
    pci: str | None = None
    software: bool = False

    @property
    def nvidia(self) -> bool:
        s = f"{self.vendor} {self.renderer}".lower()
        return self.ok and not self.software and "nvidia" in s and "llvmpipe" not in s

    def line(self) -> str:
        did = "unset" if not self.device_id else self.device_id
        if self.timed_out:
            what = "HANG (timed out)"
        elif not self.ok:
            what = f"FAIL {self.error[-160:]}"
        else:
            fps = f"{self.fps:.0f} frames/s" if self.fps else "?"
            what = f"renders: {self.vendor} | {self.renderer} | {fps}"
        pci = f" | pci {self.pci}" if self.pci else ""
        return f"  MUJOCO_EGL_DEVICE_ID={did}: {what}{pci}"


Runner = Callable[[str, dict[str, str], float], tuple[dict[str, Any] | None, bool, str]]


def run_child(code: str, env: dict[str, str], timeout: float) -> tuple[dict[str, Any] | None, bool, str]:
    """Run `code` in a fresh interpreter; returns (marked JSON or None, timed_out, output tail). Output goes to a
    file, not a pipe, and the child gets its own session, so a child stuck in the driver cannot block us."""
    with tempfile.TemporaryFile("w+") as f:
        p = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=f, stderr=subprocess.STDOUT, text=True,
                             start_new_session=True)
        timed_out = False
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            with contextlib.suppress(OSError):
                os.killpg(p.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=5)
        f.seek(0)
        text = f.read()
    res = None
    for ln in text.splitlines():
        if ln.startswith(MARK):
            with contextlib.suppress(ValueError):
                res = json.loads(ln[len(MARK):])
    return res, timed_out, text[-600:]


def child_env(device_id: str | None, env: dict[str, str] | None = None) -> dict[str, str]:
    e = dict(os.environ if env is None else env)
    e["MUJOCO_GL"] = "egl"
    e["PYOPENGL_PLATFORM"] = "egl"
    e.pop("MUJOCO_EGL_DEVICE_ID", None)
    if device_id not in (None, ""):
        e["MUJOCO_EGL_DEVICE_ID"] = str(device_id)
    return e


def enumerate_devices(env: dict[str, str] | None = None, timeout: float = TIMEOUT_S,
                      runner: Runner = run_child) -> tuple[list[dict[str, Any]], str]:
    """EGL devices in dm_control's order, with extensions and PCI address when known; ([], reason) on failure."""
    res, timed_out, tail = runner(_ENUM_CHILD, child_env(None, env), timeout)
    if timed_out:
        return [], "device enumeration timed out"
    if res is None:
        return [], f"device enumeration crashed: {tail[-200:]}"
    return list(res.get("devices", [])), str(res.get("error", ""))


def probe_device(device_id: str | None, env: dict[str, str] | None = None, timeout: float = TIMEOUT_S,
                 runner: Runner = run_child, device_info: dict[str, Any] | None = None) -> DeviceProbe:
    res, timed_out, tail = runner(_RENDER_CHILD, child_env(device_id, env), timeout)
    info = device_info or {}
    pci, software = info.get("pci"), "EGL_MESA_device_software" in info.get("extensions", "")
    if timed_out:
        return DeviceProbe(device_id, False, timed_out=True, error="timed out", pci=pci, software=software)
    if res is None:
        return DeviceProbe(device_id, False, error=f"crashed: {tail.strip()[-300:]}", pci=pci, software=software)
    return DeviceProbe(device_id, bool(res.get("ok")), res.get("vendor", ""), res.get("renderer", ""),
                       res.get("fps"), res.get("error", ""), False, pci, software)


def _norm_pci(b: str) -> str:
    from robocurate.runs.gpu import _norm_bus

    return _norm_bus(b)


def visible_pci(env: dict[str, str] | None = None) -> list[str]:
    """PCI bus ids of the CUDA_VISIBLE_DEVICES GPUs (nvidia-smi via runs/gpu.py); [] when unknown."""
    from robocurate.runs import gpu

    try:
        if env is not None and not gpu.visible_devices(env):
            return []
        return [_norm_pci(r.bus_id) for r in gpu.visible_rows()]
    except Exception:  # no nvidia-smi, GPU unavailable, ids unset: fall back to the renderer string alone
        return []


def is_good(p: DeviceProbe, visible: list[str]) -> bool:
    """NVIDIA hardware renderer, on a visible GPU when both PCI addresses are known."""
    return p.nvidia and (not visible or not p.pci or _norm_pci(p.pci) in visible)


def scan(env: dict[str, str] | None = None, timeout: float = TIMEOUT_S, runner: Runner = run_child,
         devices: list[dict[str, Any]] | None = None) -> list[DeviceProbe]:
    if devices is None:
        devices, _ = enumerate_devices(env, timeout, runner)
    n = len(devices) or 4  # enumeration failed: try the first ids; dm_control rejects out-of-range ids itself
    out = []
    for i in range(n):
        p = probe_device(str(i), env, timeout, runner, devices[i] if i < len(devices) else None)
        if not devices and "must be an integer between" in p.error:
            break
        out.append(p)
    return out


def recommendation(probes: list[DeviceProbe], visible: list[str]) -> str:
    good = [p for p in probes if is_good(p, visible)]
    if good:
        return (f"set `export MUJOCO_EGL_DEVICE_ID={good[0].device_id}` in scripts/env.sh "
                f"({good[0].renderer}), then `source scripts/env.sh` and restart")
    soft = [p for p in probes if p.ok]
    msg = "no EGL device renders on an NVIDIA GPU"
    if visible:
        msg += f" at the visible GPU's PCI address {visible}"
    if soft:
        msg += (f"; only a non-NVIDIA renderer works ({soft[0].renderer}, MUJOCO_EGL_DEVICE_ID={soft[0].device_id}), "
                "which would distort M0's eval timings")
    return (msg + ". Options: fix the NVIDIA EGL driver on this host (an admin, e.g. a reboot to clear a failed GPU), "
            "or run Task A on another host. Task B (PushT) renders with pygame and is unaffected.")


def preflight(env: dict[str, str] | None = None, timeout: float = TIMEOUT_S, runner: Runner = run_child,
              visible: list[str] | None = None) -> dict[str, Any]:
    """Pass: the configured device renders on NVIDIA (on the visible GPU when known). Returns what was found (for
    the run log). Fail: scans every device and raises EGLCheckError with the table and a recommendation."""
    e = dict(os.environ if env is None else env)
    configured = e.get("MUJOCO_EGL_DEVICE_ID") or None
    visible = visible_pci(e) if visible is None else visible
    devices, enum_err = enumerate_devices(e, timeout, runner)
    info = None
    if configured is not None and configured.isdigit() and int(configured) < len(devices):
        info = devices[int(configured)]
    p = probe_device(configured, e, timeout, runner, info)
    if is_good(p, visible):
        return {"egl_device_id": configured, "vendor": p.vendor, "renderer": p.renderer, "fps_640x480": p.fps,
                "pci": p.pci, "visible_pci": visible, "pci_verified": bool(p.pci and visible),
                "n_egl_devices": len(devices)}
    probes = scan(e, timeout, runner, devices)
    lines = ["EGL preflight FAILED for the configured device:", p.line(), "All EGL devices:",
             *[q.line() for q in probes]]
    if enum_err:
        lines.append(f"  (device enumeration: {enum_err})")
    lines.append(recommendation(probes, visible))
    raise EGLCheckError("\n".join(lines))


def guard(env_type: str, env: dict[str, str] | None = None, log: Callable[[str], None] = print) -> dict | None:
    """Entry point for the GPU commands (robocurate run / prepare --backend local, gpu_phase_rollouts): skip tasks
    that do not render through EGL; probe only while the GPU is free (CLAUDE.md: nvidia-smi before any GPU work).
    Raises EGLCheckError when the configured device is not an NVIDIA renderer on the visible GPU."""
    from robocurate.runs import gpu

    env = dict(os.environ if env is None else env)
    if env_type not in EGL_ENV_TYPES or env.get("MUJOCO_GL", "").lower() != "egl":
        return None
    try:
        gpu.check_free()
    except (gpu.GPUBusy, gpu.GPUUnavailable) as e:
        log(f"EGL preflight skipped: GPU not free ({e}); run `python -m robocurate.sim.egl_check` when it is")
        return None
    r = preflight(env)
    log(f"EGL preflight OK: {r['renderer']} (MUJOCO_EGL_DEVICE_ID={r['egl_device_id'] or 'unset'})")
    return r


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="egl_check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--scan", action="store_true", help="probe every EGL device and print a table")
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S, help="seconds per device (a dead GPU hangs)")
    a = ap.parse_args(argv)
    visible = visible_pci()
    print(f"visible GPU PCI: {visible or 'unknown'}; MUJOCO_EGL_DEVICE_ID="
          f"{os.environ.get('MUJOCO_EGL_DEVICE_ID') or 'unset'}", flush=True)
    if a.scan:
        probes = scan(timeout=a.timeout)
        for p in probes:
            print(p.line(), flush=True)
        print(recommendation(probes, visible))
        return 0 if any(is_good(p, visible) for p in probes) else 2
    try:
        r = preflight(timeout=a.timeout, visible=visible)
    except EGLCheckError as err:
        print(err, file=sys.stderr)
        return 2
    print("EGL preflight OK: " + json.dumps(r))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
