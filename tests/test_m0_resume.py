"""M0 stages b-d rerun on every invocation; their probe directories must not block a restart. Regression for kyoto,
2026-11-28: an attempt stopped during stage b left smoke_subset (half written) and smoke_w4, and the restart died
with "FileExistsError: .../m0/a/smoke_subset is not empty" (data/subset.py materialize_subset)."""

from types import SimpleNamespace

import pytest

from robocurate.launch import m0


def _stale(workdir, name):
    d = workdir / name
    (d / "train" / "meta").mkdir(parents=True)
    (d / "train" / "meta" / "info.json").write_text("{half written")
    return d


def test_fresh_dir_removes_only_the_named_child(tmp_path):
    keep = tmp_path / "m0_pipeline.log"
    keep.write_text("log")
    other = _stale(tmp_path, "smoke_w8")
    d = m0.fresh_dir(tmp_path, "smoke_w4")
    assert not d.exists()  # absent is fine
    _stale(tmp_path, "smoke_w4")
    d = m0.fresh_dir(tmp_path, "smoke_w4")
    assert d == tmp_path.resolve() / "smoke_w4" and not d.exists()
    assert keep.read_text() == "log" and other.exists()
    for bad in ("", ".", "..", "a/b", "../x"):
        with pytest.raises(m0.KitError):
            m0.fresh_dir(tmp_path, bad)


def test_local_probe_dataset_rebuilds_a_half_written_smoke_subset(tmp_path, monkeypatch):
    import robocurate.data.hub as hub
    import robocurate.data.subset as subset

    _stale(tmp_path, "smoke_subset")
    seen = {}

    def materialize(repo_id, root, episodes, output_dir):  # the real function's precondition, then a write
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"{output_dir} is not empty")
        seen["out"], seen["eps"] = output_dir, episodes
        (output_dir / "train").mkdir(parents=True)
        return output_dir / "train"

    monkeypatch.setattr(hub, "load_metadata", lambda repo: SimpleNamespace(total_episodes=3))
    monkeypatch.setattr(subset, "materialize_subset", materialize)
    probe = m0.LocalProbe(SimpleNamespace(dataset="lerobot/aloha_sim_transfer_cube_human"), tmp_path)
    root = probe._dataset()
    assert root == tmp_path.resolve() / "smoke_subset" / "train" and seen["eps"] == [0, 1, 2]
    assert not (tmp_path / "smoke_subset" / "train" / "meta").exists()  # the stale half-written copy is gone


def test_local_probe_smoke_and_timing_dirs_are_fresh(tmp_path):
    probe = m0.LocalProbe(SimpleNamespace(dataset="x"), tmp_path)
    for name in ("smoke_w4", "evaltiming_b10"):
        _stale(tmp_path, name)
        assert not probe.fresh(name).exists()
