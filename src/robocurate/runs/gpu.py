"""GPU etiquette helpers (CLAUDE.md): the shared-GPU busy check and a peak-memory poller.

Busy rule: refuse to start if any process NOT owned by the current user uses > 2 GB, or if GPU utilization
is > 10% while any foreign process is present. Parsing is separated from querying so it is CPU-testable.

Every check is about the GPU(s) named in CUDA_VISIBLE_DEVICES, i.e. the GPU our runs use. nvidia-smi is queried
for all cards (with uuid, index and bus id per row) and the visible ones are selected from those rows; compute
processes are matched by gpu_uuid. Unselected, a multi-GPU host mixes cards: the busy check judged other cards' users
and the samplers read the host's first card. `nvidia-smi -i` is not used: on kyoto (2026-11-28), with GPU0 failed
("Unable to determine the device handle for GPU0 ..."), the unscoped query returned GPU1's row (error on stderr,
exit 0) while `-i <GPU1 uuid>` returned no row. Name the GPU by UUID (`nvidia-smi -L`); an integer index is
accepted only with CUDA_DEVICE_ORDER=PCI_BUS_ID, because CUDA's default order (FASTEST_FIRST) need not match
nvidia-smi's.
"""

from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass

FOREIGN_MEM_MB = 2048
FOREIGN_UTIL_PCT = 10


class GPUBusy(RuntimeError):
    pass


class GPUUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class GPUProc:
    pid: int
    used_mb: float
    user: str


def _floats(line: str, n: int) -> list[float] | None:
    """The first n comma-separated fields as floats ("[N/A]" -> 0), or None for a non-data line (nvidia-smi prints
    per-device errors such as "Unable to determine the device handle for GPU0: ..." among its rows)."""
    parts = [x.strip() for x in line.split(",")]
    if len(parts) < n:
        return None
    try:
        return [0.0 if x in ("[N/A]", "") else float(x) for x in parts[:n]]
    except ValueError:
        return None


def parse_compute_apps(text: str) -> list[tuple[int, float]]:
    """Parse `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`."""
    rows = (_floats(line, 2) for line in text.strip().splitlines() if line.strip())
    return [(int(r[0]), r[1]) for r in rows if r is not None]


def parse_utilization(text: str) -> list[float]:
    """Parse `nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits` (one line per GPU)."""
    rows = (_floats(line, 1) for line in text.strip().splitlines() if line.strip())
    return [r[0] for r in rows if r is not None]


def parse_util_mem(text: str) -> list[tuple[float, float]]:
    """Parse `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits` -> (%, MiB)."""
    rows = (_floats(line, 2) for line in text.strip().splitlines() if line.strip())
    return [(r[0], r[1]) for r in rows if r is not None]


def visible_devices(env: dict | None = None) -> list[str]:
    """GPU ids in CUDA_VISIBLE_DEVICES (UUIDs, indices or bus ids); [] when unset or empty."""
    v = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES", "")
    return [t.strip() for t in v.split(",") if t.strip()]


def _check_ids(env: dict | None = None) -> list[str]:
    env = os.environ if env is None else env
    ids = visible_devices(env)
    if not ids:
        raise GPUUnavailable("CUDA_VISIBLE_DEVICES is unset or empty: name the GPU to use (its UUID, nvidia-smi -L)")
    if any(t.lstrip("-").isdigit() for t in ids) and env.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise GPUUnavailable(f"CUDA_VISIBLE_DEVICES={','.join(ids)} uses indices: set CUDA_DEVICE_ORDER=PCI_BUS_ID "
                             "(CUDA's default order may differ from nvidia-smi's) or use the GPU UUID")
    return ids


@dataclass(frozen=True)
class GPURow:
    index: str
    uuid: str
    bus_id: str
    util: float
    mem_mb: float


GPU_FIELDS = "index,uuid,pci.bus_id,utilization.gpu,memory.used"


def parse_gpu_rows(text: str) -> list[GPURow]:
    """Parse `nvidia-smi --query-gpu=index,uuid,pci.bus_id,utilization.gpu,memory.used --format=csv,noheader,nounits`.
    Non-data lines (per-device errors) are dropped."""
    out = []
    for line in text.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 5 or not parts[1].startswith("GPU-"):
            continue
        nums = _floats(",".join(parts[3:5]), 2)
        if nums is not None:
            out.append(GPURow(parts[0], parts[1], parts[2], nums[0], nums[1]))
    return out


def _norm_bus(b: str) -> str:
    return b.lower().split(":", 1)[-1] if b.count(":") == 2 else b.lower()  # 00000000:2E:00.0 == 2E:00.0


def select_rows(rows: list[GPURow], ids: list[str]) -> list[GPURow]:
    """The rows CUDA_VISIBLE_DEVICES names (by UUID, index or bus id), in its order. Raises if any id is missing."""
    out = []
    for t in ids:
        hit = [r for r in rows if t.lower() == r.uuid.lower() or t == r.index
               or (":" in t and _norm_bus(t) == _norm_bus(r.bus_id))]
        if not hit:
            raise GPUUnavailable(f"CUDA_VISIBLE_DEVICES id {t} is not among nvidia-smi's GPUs "
                                 f"({', '.join(f'{r.index}={r.uuid}' for r in rows) or 'none listed'})")
        out.append(hit[0])
    return out


def parse_compute_apps_by_gpu(text: str) -> list[tuple[str, int, float]]:
    """Parse `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits`."""
    out = []
    for line in text.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3 or not parts[0].startswith("GPU-"):
            continue
        nums = _floats(",".join(parts[1:3]), 2)
        if nums is not None:
            out.append((parts[0], int(nums[0]), nums[1]))
    return out


def decide_busy(procs: list[GPUProc], util: list[float], me: str) -> str | None:
    """Reason string if the GPU is busy by the CLAUDE.md rule, else None."""
    foreign = [p for p in procs if p.user != me]
    for p in foreign:
        if p.used_mb > FOREIGN_MEM_MB:
            return f"pid {p.pid} ({p.user}) uses {p.used_mb:.0f} MB > {FOREIGN_MEM_MB} MB"
    if foreign and any(u > FOREIGN_UTIL_PCT for u in util):
        return f"GPU utilization {max(util):.0f}% > {FOREIGN_UTIL_PCT}% with foreign processes present"
    return None


def _exec(argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, timeout=30)


def _smi(*args: str) -> str:
    """nvidia-smi over all GPUs. A non-zero exit with no output is an error; otherwise the parsers keep data rows
    only (a failed card's error line is dropped) and the caller selects the visible GPU's rows."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        raise GPUUnavailable("nvidia-smi not found")
    p = _exec([exe, *args])
    if p.returncode != 0 and not p.stdout.strip():
        raise GPUUnavailable(f"nvidia-smi {' '.join(args)} exited {p.returncode}: {p.stderr.strip()[:300]}")
    return p.stdout


def visible_rows() -> list[GPURow]:
    ids = _check_ids()
    return select_rows(parse_gpu_rows(_smi(f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits")), ids)


def _owner(pid: int) -> str:
    r = subprocess.run(["ps", "-o", "user=", "-p", str(pid)], capture_output=True, text=True)
    return r.stdout.strip() or "?"


def query() -> tuple[list[GPUProc], list[float]]:
    """Compute processes and utilization of the visible GPU(s)."""
    rows = visible_rows()
    uuids = {r.uuid.lower() for r in rows}
    apps = [(pid, mb) for u, pid, mb in parse_compute_apps_by_gpu(
        _smi("--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits")) if u.lower() in uuids]
    return [GPUProc(pid, mb, _owner(pid)) for pid, mb in apps], [r.util for r in rows]


def util_mem() -> tuple[float, float]:
    """(max utilization %, max used memory GiB) over the visible GPU(s)."""
    rows = visible_rows()
    return max(r.util for r in rows), max(r.mem_mb for r in rows) / 1024


def check_free() -> None:
    procs, util = query()
    reason = decide_busy(procs, util, getpass.getuser())
    if reason:
        raise GPUBusy(reason)


class PeakMemPoller:
    """Polls nvidia-smi for one pid's used memory; records the max (MB). Use as a context manager."""

    def __init__(self, pid: int, interval_s: float = 5.0):
        self.pid, self.interval_s = pid, interval_s
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                for pid, mb in parse_compute_apps(
                    _smi("--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
                ):
                    if pid == self.pid:
                        self.peak_mb = mb if self.peak_mb is None else max(self.peak_mb, mb)
            except (GPUUnavailable, subprocess.SubprocessError):
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> PeakMemPoller:
        self._t.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._t.join(timeout=self.interval_s + 5)
