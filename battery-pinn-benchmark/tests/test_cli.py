import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from battery_pinn.cli import _fingerprint, _load_run, _remove_run_cache, main
from battery_pinn.train import CONFIGS

pytest.importorskip("pybamm")


def test_quick_benchmark_writes_every_output(tmp_path):
    main(["benchmark", "--quick", "--seeds", "0", "--out", str(tmp_path)])
    for name in ("summary.md", "metrics.csv", "reference_check.csv", "problem.json", "predictions_seed0.npz",
                 "histories_seed0.json", "figures/profiles.png", "figures/surface_error.png", "figures/training.png"):
        assert (tmp_path / name).exists(), name
    assert not (tmp_path / "runs").exists()
    with open(tmp_path / "metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["config"] for r in rows] == ["A", "B", "C", "D", "E", "F"]
    iterations = [int(r["lbfgs_iterations"]) for r in rows]
    assert iterations[:4] == [0, 0, 0, 0] and all(0 < n <= 40 for n in iterations[4:])
    for name in ("metrics.csv", "reference_check.csv"):
        assert b"\r\n" not in (tmp_path / name).read_bytes(), name
    with open(tmp_path / "reference_check.csv", newline="") as f:
        ref = list(csv.DictReader(f))
    assert all(float(r["mass_balance_max_abs"]) < 1e-8 for r in ref)   # finite volumes conserve mass
    # summarize rebuilds the same summary from the saved files
    before = (tmp_path / "summary.md").read_text()
    (tmp_path / "summary.md").unlink()
    main(["summarize", "--out", str(tmp_path)])
    assert (tmp_path / "summary.md").read_text() == before


def test_a_saved_run_is_reused_only_with_the_same_settings(tmp_path, problem):
    config = CONFIGS["A"]
    saved = tmp_path / "A_0.npz"
    fingerprint = _fingerprint(config, problem)
    np.savez(saved, row=json.dumps({"config": "A"}), pred=np.zeros((2, 2)), history=json.dumps([]),
             fingerprint=fingerprint)
    assert _load_run(saved, fingerprint)[0] == {"config": "A"}
    assert _load_run(saved, _fingerprint(replace(config, adam_steps=10), problem)) is None
    assert _load_run(saved, _fingerprint(config, replace(problem, duration=1000.0))) is None
    assert _load_run(tmp_path / "missing.npz", fingerprint) is None
    np.savez(saved, row=json.dumps({}), pred=np.zeros((2, 2)), history=json.dumps([]))   # saved by older code
    assert _load_run(saved, fingerprint) is None


def test_saved_files_are_named_after_the_seed_that_was_run(tmp_path):
    main(["benchmark", "--quick", "--configs", "C", "--seeds", "3", "--out", str(tmp_path)])
    assert (tmp_path / "predictions_seed3.npz").exists() and (tmp_path / "histories_seed3.json").exists()
    assert not (tmp_path / "predictions_seed0.npz").exists()
    (tmp_path / "summary.md").unlink()
    main(["summarize", "--out", str(tmp_path)])                 # finds the seed-3 files by itself
    assert (tmp_path / "summary.md").exists()


def test_run_cache_is_removed_without_deleting_other_files(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "A_0.npz").write_bytes(b"x")
    (runs / ".DS_Store").write_bytes(b"x")                      # dropped by macOS: not a reason to stop
    _remove_run_cache(runs, log=lambda message: None)
    assert not runs.exists()
    runs.mkdir()
    (runs / "A_0.npz").write_bytes(b"x")
    (runs / "notes.txt").write_text("mine")
    messages = []
    _remove_run_cache(runs, log=messages.append)
    assert (runs / "notes.txt").exists() and not (runs / "A_0.npz").exists()
    assert "notes.txt" in messages[0]


def test_reference_command_prints_both_meshes(capsys):
    main(["reference"])
    out = capsys.readouterr().out
    assert "20 cells" in out and "100 cells" in out
