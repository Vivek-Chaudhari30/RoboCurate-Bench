"""nvidia-smi queries are scoped to CUDA_VISIBLE_DEVICES (runs/gpu.py). Regression for kyoto, 2026-11-28: GPU0 had
failed ("Unable to determine the device handle for GPU0: 0000:2D:00.0: Unknown Error"), GPU1 (an RTX A6000) was
healthy, and every unscoped query either errored or read the wrong card. CPU only: nvidia-smi is faked."""

import subprocess

import pytest

from robocurate.runs import gpu

UUID = "GPU-c497447b-5422-d843-1228-d007ad261e09"
GPU0_ERR = "Unable to determine the device handle for GPU0: 0000:2D:00.0: Unknown Error"


class FakeSmi:
    """Unscoped: GPU0's error line plus GPU1's row, exit 255. Scoped to GPU1 (-i UUID or -i 1): GPU1's row only."""

    def __init__(self, util="7", mem="15", apps="4321, 3000"):
        self.util, self.mem, self.apps, self.calls = util, mem, apps, []

    def __call__(self, argv):
        self.calls.append(argv)
        scoped = "-i" in argv and argv[argv.index("-i") + 1] in (UUID, "1")
        q = next(a for a in argv if a.startswith("--query"))
        if q.startswith("--query-compute-apps"):
            row = self.apps
        elif "memory.used" in q:
            row = f"{self.util}, {self.mem}"
        else:
            row = self.util
        out = row + "\n" if scoped else f"{GPU0_ERR}\n{row}\n"
        return subprocess.CompletedProcess(argv, 0 if scoped else 255, out, "" if scoped else GPU0_ERR)


@pytest.fixture
def smi(monkeypatch):
    fake = FakeSmi()
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(gpu, "_exec", fake)
    monkeypatch.setattr(gpu, "_owner", lambda pid: "alice")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", UUID)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    return fake


def test_parsers_skip_nvidia_smi_device_error_lines():
    assert gpu.parse_utilization(f"{GPU0_ERR}\n0\n") == [0.0]
    assert gpu.parse_compute_apps(f"{GPU0_ERR}\n1949, 4\n") == [(1949, 4.0)]
    assert gpu.parse_util_mem(f"{GPU0_ERR}\n12, 2048\n") == [(12.0, 2048.0)]
    assert gpu.parse_compute_apps("1234, [N/A]\n") == [(1234, 0.0)]


def test_every_query_is_scoped_to_the_visible_gpu(smi):
    procs, util = gpu.query()
    assert util == [7.0] and [(p.pid, p.used_mb, p.user) for p in procs] == [(4321, 3000.0, "alice")]
    assert gpu.util_mem() == (7.0, 15 / 1024)
    assert smi.calls and all(c[1:3] == ["-i", UUID] for c in smi.calls)
    assert "3000 MB" in gpu.decide_busy(procs, util, "vivek")  # the busy rule judges the card we will use


def test_index_needs_pci_bus_order(smi, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(gpu.GPUUnavailable, match="CUDA_DEVICE_ORDER=PCI_BUS_ID"):
        gpu.query()
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert gpu.query()[1] == [7.0] and smi.calls[-1][1:3] == ["-i", "1"]


def test_empty_cuda_visible_devices_is_an_error(smi, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(gpu.GPUUnavailable, match="unset or empty"):
        gpu.query()


def test_failed_query_raises_instead_of_reporting_free(monkeypatch):
    """A visible GPU that itself fails: no row, non-zero exit -> GPUUnavailable (stage a stops), never 'free'."""
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(gpu, "_exec", lambda argv: subprocess.CompletedProcess(argv, 255, "", GPU0_ERR))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", UUID)
    with pytest.raises(gpu.GPUUnavailable, match="exited 255"):
        gpu.query()
    monkeypatch.setattr(gpu, "_exec", lambda argv: subprocess.CompletedProcess(argv, 0, f"{GPU0_ERR}\n", ""))
    with pytest.raises(gpu.GPUUnavailable, match="no utilization row"):
        gpu.query()


def test_m0_util_sampler_reads_the_visible_gpu(smi):
    from robocurate.launch.m0 import UtilSampler

    smi.util, smi.mem = "63", "10240"
    with UtilSampler(interval_s=0.01) as us:
        import time

        t0 = time.time()
        while not us.samples and time.time() - t0 < 5:
            time.sleep(0.01)
    assert us.mean_util == 63.0 and us.peak_mem_gb == 10.0
    assert all(c[1:3] == ["-i", UUID] for c in smi.calls)
