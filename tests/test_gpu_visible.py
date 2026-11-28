"""GPU checks look at the GPU(s) named in CUDA_VISIBLE_DEVICES only (runs/gpu.py). Regression for kyoto, 2026-11-28:
GPU0 had failed ("Unable to determine the device handle for GPU0: 0000:2D:00.0: Unknown Error"), GPU1 (an RTX A6000)
was healthy. The unscoped query printed GPU1's row on stdout (error on stderr, exit 0); `nvidia-smi -i <GPU1 uuid>`
printed no row, which stopped M0 stage a ("no utilization row"). CPU only: nvidia-smi is faked."""

import subprocess

import pytest

from robocurate.runs import gpu

UUID1 = "GPU-c497447b-5422-d843-1228-d007ad261e09"
UUID2 = "GPU-11111111-2222-3333-4444-555555555555"
GPU0_ERR = "Unable to determine the device handle for GPU0: 0000:2D:00.0: Unknown Error"


class KyotoSmi:
    """kyoto's observed behaviour. Unscoped: GPU1's row on stdout, GPU0's error on stderr, exit 0.
    Scoped with -i: no row (what broke PR #11's version). `cards` adds healthy cards for the multi-GPU case."""

    def __init__(self, cards=None, apps=None):
        self.cards = cards or [("1", UUID1, "00000000:2E:00.0", 7, 15)]
        self.apps = apps if apps is not None else [(UUID1, 4321, 3000)]
        self.calls = []

    def __call__(self, argv):
        self.calls.append(argv)
        if "-i" in argv:
            return subprocess.CompletedProcess(argv, 0, "", GPU0_ERR)
        q = next(a for a in argv if a.startswith("--query"))
        if q.startswith("--query-compute-apps=gpu_uuid"):
            out = "".join(f"{u}, {p}, {m}\n" for u, p, m in self.apps)
        elif q.startswith("--query-compute-apps"):
            out = "".join(f"{p}, {m}\n" for _, p, m in self.apps)
        else:
            out = "".join(f"{i}, {u}, {b}, {ut}, {mem}\n" for i, u, b, ut, mem in self.cards)
        return subprocess.CompletedProcess(argv, 0, out, GPU0_ERR)


@pytest.fixture
def smi(monkeypatch):
    fake = KyotoSmi()
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(gpu, "_exec", fake)
    monkeypatch.setattr(gpu, "_owner", lambda pid: "alice")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", UUID1)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    return fake


def test_parsers_skip_nvidia_smi_device_error_lines():
    assert gpu.parse_utilization(f"{GPU0_ERR}\n0\n") == [0.0]
    assert gpu.parse_compute_apps(f"{GPU0_ERR}\n1949, 4\n") == [(1949, 4.0)]
    rows = gpu.parse_gpu_rows(f"{GPU0_ERR}\n1, {UUID1}, 00000000:2E:00.0, 0, [N/A]\n")
    assert rows == [gpu.GPURow("1", UUID1, "00000000:2E:00.0", 0.0, 0.0)]
    assert gpu.parse_compute_apps_by_gpu(f"{GPU0_ERR}\n{UUID1}, 77, 512\n") == [(UUID1, 77, 512.0)]


def test_kyoto_query_finds_the_visible_gpu_without_dash_i(smi):
    procs, util = gpu.query()
    assert util == [7.0] and [(p.pid, p.used_mb, p.user) for p in procs] == [(4321, 3000.0, "alice")]
    assert gpu.util_mem() == (7.0, 15 / 1024)
    assert smi.calls and not any("-i" in c for c in smi.calls)
    assert "3000 MB" in gpu.decide_busy(procs, util, "vivek")


def test_other_cards_and_their_processes_are_ignored(smi):
    smi.cards = [("0", UUID2, "00000000:2D:00.0", 95, 40000), ("1", UUID1, "00000000:2E:00.0", 0, 15)]
    smi.apps = [(UUID2, 999, 40000), (UUID1, 4321, 100)]
    procs, util = gpu.query()
    assert util == [0.0] and [p.pid for p in procs] == [4321]
    assert gpu.decide_busy(procs, util, "vivek") is None  # alice's 40 GB job on the other card does not block us
    assert gpu.util_mem() == (0.0, 15 / 1024)


def test_ids_by_index_and_bus_id(smi, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(gpu.GPUUnavailable, match="CUDA_DEVICE_ORDER=PCI_BUS_ID"):
        gpu.query()
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert gpu.query()[1] == [7.0]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0000:2E:00.0")
    assert gpu.query()[1] == [7.0]


def test_unknown_or_empty_id_is_an_error(smi, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", UUID2)
    with pytest.raises(gpu.GPUUnavailable, match=f"not among nvidia-smi's GPUs \\(1={UUID1}\\)"):
        gpu.query()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(gpu.GPUUnavailable, match="unset or empty"):
        gpu.query()


def test_failed_query_raises_instead_of_reporting_free(monkeypatch):
    """No row for the visible GPU (it failed too) -> GPUUnavailable (stage a stops), never 'free'."""
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", UUID1)
    monkeypatch.setattr(gpu, "_exec", lambda argv: subprocess.CompletedProcess(argv, 255, "", GPU0_ERR))
    with pytest.raises(gpu.GPUUnavailable, match="exited 255"):
        gpu.query()
    monkeypatch.setattr(gpu, "_exec", lambda argv: subprocess.CompletedProcess(argv, 0, f"{GPU0_ERR}\n", ""))
    with pytest.raises(gpu.GPUUnavailable, match="none listed"):
        gpu.query()


def test_m0_util_sampler_reads_the_visible_gpu(smi):
    import time

    from robocurate.launch.m0 import UtilSampler

    smi.cards = [("0", UUID2, "00000000:2D:00.0", 99, 1024), ("1", UUID1, "00000000:2E:00.0", 63, 10240)]
    with UtilSampler(interval_s=0.01) as us:
        t0 = time.time()
        while not us.samples and time.time() - t0 < 5:
            time.sleep(0.01)
    assert us.mean_util == 63.0 and us.peak_mem_gb == 10.0
