"""Command line: `battery-pinn benchmark` reproduces every number and figure in the README."""
import argparse
import csv
import hashlib
import json
import shutil
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import __version__, analytic, plots
from .metrics import compare
from .model import predict
from .problem import ParticleProblem
from .reference import PARAMETER_SET, negative_ocp, solve_spm
from .train import CONFIGS, quick, train

TAU = np.linspace(0.0, 1.0, 121)
R = np.linspace(0.0, 1.0, 101)

# Files an operating system may drop into a folder on its own; they do not stop the run cache being removed.
OS_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}


def seed_files(out: Path, seed: int):
    """The predictions and training histories saved for one seed (the first one run)."""
    return out / f"predictions_seed{seed}.npz", out / f"histories_seed{seed}.json"


def _remove_run_cache(done: Path, log=print):
    """Delete the saved runs once the benchmark has written its results.

    Files this program did not write are left in place, with a note, rather than deleted
    or allowed to stop the benchmark at its last step.
    """
    for f in done.glob("*.npz"):
        f.unlink()
    others = sorted(p.name for p in done.iterdir() if p.name not in OS_FILES)
    if others:
        log(f"left {done} in place: it also holds {', '.join(others)}")
        return
    shutil.rmtree(done)


def reference_check(log=print):
    """Solve PyBaMM at two resolutions and compare each with the exact solution."""
    rows = []
    sols = {}
    for n_r in (20, 100):
        s = solve_spm(n_r=n_r)
        sols[n_r] = s
        exact = analytic.concentration(s.problem, s.tau, s.r)
        exact_surface = analytic.concentration(s.problem, s.tau, [1.0])[:, 0]
        # PyBaMM's columns are cell centres: use its cell volumes for the mass balance and its
        # own surface values (extrapolated from the cells) for the surface errors.
        m = compare(s.c, exact, s.tau, s.r, s.problem, ocp=negative_ocp, edges=s.r_edges,
                    surface=(s.c_surface, exact_surface))
        rows.append({"cells": n_r, "solve_seconds": s.solve_seconds, **m})
        log(f"PyBaMM, {n_r} cells: relative L2 {m['relative_l2']:.2e}, max |error| {m['max_abs']:.2e}, "
            f"solved in {s.solve_seconds:.2f} s")
    return sols, rows


def _code_hash() -> str:
    """A digest of this package's source, so that a saved run is reused only by the same code."""
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def _fingerprint(config, problem: ParticleProblem) -> str:
    return json.dumps({"version": __version__, "code": _code_hash(), "config": asdict(config),
                       "problem": problem.to_dict()}, sort_keys=True)


def _load_run(saved: Path, fingerprint: str):
    """(row, pred, history) from a finished run saved by the same code and settings, else None."""
    if not saved.exists():
        return None
    d = np.load(saved, allow_pickle=False)
    if "fingerprint" not in d.files or str(d["fingerprint"]) != fingerprint:
        return None
    return json.loads(str(d["row"])), d["pred"], json.loads(str(d["history"]))


def run_benchmark(out: Path, keys, seeds, is_quick=False, log=print):
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    sols, ref_rows = reference_check(log)
    pyb = sols[20]
    problem = pyb.problem
    problem.save(out / "problem.json")
    log(f"c0 = {problem.c0:.4f}, beta = {problem.beta:.5f}, t_max = {problem.t_max:.4f} diffusion times")

    exact = analytic.concentration(problem, TAU, R)
    rows, keep = [], {}
    # Each finished run is saved at once, so an interrupted benchmark resumes where it stopped.
    done = out / "runs"
    done.mkdir(exist_ok=True)
    for key in keys:
        for seed in seeds:
            config = replace(CONFIGS[key], seed=seed)
            if is_quick:
                config = quick(config)
            saved = done / f"{key}_{seed}{'_quick' if is_quick else ''}.npz"
            fingerprint = _fingerprint(config, problem)
            previous = _load_run(saved, fingerprint)
            if previous is not None:
                row, pred, history = previous
                log(f"already done: {config.name}, seed {seed}")
            else:
                if saved.exists():
                    log(f"saved run for {config.name}, seed {seed} came from other code or settings; training again")
                log(f"training {config.name}, seed {seed}")
                result = train(problem, config)
                start = time.perf_counter()
                pred = predict(result.net, problem, config.formulation, TAU, R)
                infer = time.perf_counter() - start
                m = compare(pred, exact, TAU, R, problem, ocp=negative_ocp)
                pred_pyb = predict(result.net, problem, config.formulation, pyb.tau, pyb.r)
                m["relative_l2_vs_pybamm"] = float(np.linalg.norm(pred_pyb - pyb.c) / np.linalg.norm(pyb.c))
                row = {"config": key, "name": config.name, "seed": seed, "train_seconds": result.seconds,
                       "inference_seconds": infer, "best_step": result.best_step,
                       "best_validation_loss": result.best_validation_loss,
                       "lbfgs_iterations": result.lbfgs_iterations, **m}
                history = result.history
                np.savez(saved, row=json.dumps(row), pred=pred, history=json.dumps(history), fingerprint=fingerprint)
                log(f"  relative L2 {m['relative_l2']:.2e}, surface max {m['surface_max_abs']:.2e}, "
                    f"trained in {result.seconds:.0f} s")
            rows.append(row)
            if seed == seeds[0]:
                keep[key] = (pred, history)

    _write_csv(out / "metrics.csv", rows)
    _write_csv(out / "reference_check.csv", ref_rows)
    predictions, histories = seed_files(out, seeds[0])
    np.savez_compressed(predictions, tau=TAU, r=R, exact=exact, pybamm_tau=pyb.tau,
                        pybamm_c_surface=pyb.c_surface, **{f"pinn_{k}": v[0].astype(np.float32) for k, v in keep.items()})
    histories.write_text(json.dumps({k: v[1] for k, v in keep.items()}, indent=1) + "\n")
    render(out)
    _remove_run_cache(done, log)
    log(f"wrote {out / 'summary.md'}")


def render(out: Path):
    """Write summary.md and the figures from the saved outputs, without retraining."""
    problem = ParticleProblem.load(out / "problem.json")
    rows = _read_csv(out / "metrics.csv")
    ref_rows = _read_csv(out / "reference_check.csv")
    keys = list(dict.fromkeys(r["config"] for r in rows))
    seeds = list(dict.fromkeys(int(r["seed"]) for r in rows))
    predictions, history_file = seed_files(out, seeds[0])
    saved = np.load(predictions)
    histories = json.loads(history_file.read_text())
    pinn = {k: saved[f"pinn_{k}"].astype(float) for k in keys}
    tau, r, exact = saved["tau"], saved["r"], saved["exact"]
    best = "E" if "E" in pinn else keys[-1]
    (out / "figures").mkdir(exist_ok=True)
    plots.profiles(out / "figures" / "profiles.png", tau, r, exact, pinn[best], saved["pybamm_tau"],
                   saved["pybamm_c_surface"], label=f"PINN ({best})")
    plots.surface_error(out / "figures" / "surface_error.png", tau, {k: pinn[k][:, -1] - exact[:, -1] for k in keys},
                        seed=seeds[0])
    plots.training_curves(out / "figures" / "training.png", histories, seed=seeds[0])
    (out / "summary.md").write_text(_summary(problem, ref_rows, rows, keys, seeds, histories))


def _read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            try:
                row[k] = float(v)
            except ValueError:
                pass
    return rows


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _median_range(values, fmt):
    if len(values) == 1:
        return fmt.format(values[0])
    return f"{fmt.format(statistics.median(values))} ({fmt.format(min(values))}–{fmt.format(max(values))})"


def _summary(problem, ref_rows, rows, keys, seeds, histories):
    def lbfgs(rs):
        """L-BFGS iterations taken, or a dash for configurations without L-BFGS."""
        if all(r["lbfgs_iterations"] == 0 for r in rs):
            return "–"
        return _median_range([r["lbfgs_iterations"] for r in rs], "{:.0f}")

    lines = ["# Results", "",
             "Generated by `battery-pinn benchmark`. Values for the PINN are the median over seeds "
             f"{', '.join(map(str, seeds))}, with the range in brackets.", "",
             f"## Problem (PyBaMM's {PARAMETER_SET} parameters, negative particle, 1C discharge for 1 h)", "",
             "| quantity | value |", "|---|---:|",
             f"| particle radius R | {problem.radius:.3g} m |",
             f"| diffusivity D | {problem.diffusivity:.3g} m²/s |",
             f"| diffusion time R²/D | {problem.diffusion_time:.0f} s |",
             f"| surface flux | {problem.surface_flux:.4g} mol/m²/s |",
             f"| initial c/c_max | {problem.c0:.4f} |",
             f"| scaled surface gradient beta | {problem.beta:.5f} |",
             f"| duration in diffusion times | {problem.t_max:.4f} |", "",
             "## PyBaMM against the exact solution", "",
             "| radial cells | relative L2 error | max abs error (c/c_max) | max abs error, surface "
             "| mass balance, max abs | surface potential error (mV) | solve time (s) |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in ref_rows:
        lines.append(f"| {row['cells']:.0f} | {row['relative_l2']:.1e} | {row['max_abs']:.1e} | {row['surface_max_abs']:.1e} "
                     f"| {row['mass_balance_max_abs']:.1e} | {row['surface_ocp_max_mV']:.2g} | {row['solve_seconds']:.2f} |")
    lines += ["", "Errors inside the particle are at PyBaMM's cell centres; surface errors use PyBaMM's surface "
              "concentration, which it extrapolates from the cells; the mass balance uses the cell volumes."]
    lines += ["", "## PINN against the exact solution", "",
              "| configuration | relative L2 error | max abs error, surface | max abs error, t < 0.1 t_end "
              "| max abs error, t ≥ 0.1 t_end | mass balance, max abs | surface potential error (mV) "
              "| relative L2 vs PyBaMM | L-BFGS iterations | training time (s) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in keys:
        rs = [r for r in rows if r["config"] == key]
        col = lambda k, f="{:.1e}": _median_range([r[k] for r in rs], f)
        lines.append(f"| {rs[0]['name']} | {col('relative_l2')} | {col('surface_max_abs')} | {col('max_abs_early')} "
                     f"| {col('max_abs_late')} | {col('mass_balance_max_abs')} | {col('surface_ocp_max_mV', '{:.2f}')} "
                     f"| {col('relative_l2_vs_pybamm')} | {lbfgs(rs)} "
                     f"| {col('train_seconds', '{:.0f}')} |")
    infer = statistics.median(r["inference_seconds"] for r in rows)
    solves = " and ".join(f"{r['solve_seconds']:.2f} s ({r['cells']:.0f} cells)" for r in ref_rows)
    lines += ["", f"Evaluating a trained network on the {len(TAU)} x {len(R)} grid takes {infer * 1e3:.1f} ms "
              f"(median). PyBaMM builds and solves the whole cell model in {solves}.", ""]
    noise = _timing_noise(histories, seeds[0])
    if noise:
        lines += [noise, ""]
    return "\n".join(lines)


def _timing_noise(histories: dict, seed: int) -> str:
    """How much wall-clock time varies between runs, from work that two configurations repeat exactly.

    E repeats D's Adam stage and F repeats A's (same seed, same steps), so their clocks at
    the end of Adam differ only by noise.
    """
    pairs = []
    for a, b in (("D", "E"), ("A", "F")):
        if a in histories and b in histories:
            ta, tb = (max(h["seconds"] for h in histories[k] if h["stage"] == "adam") for k in (a, b))
            pairs.append(f"{ta:.0f} s and {tb:.0f} s ({a} and {b})")
    if not pairs:
        return ""
    return ("Training times are wall-clock times and vary between runs: E repeats D's Adam stage exactly, and F "
            f"repeats A's, yet for seed {seed} those identical stages took " + "; ".join(pairs) + ".")


def main(argv=None):
    p = argparse.ArgumentParser(prog="battery-pinn", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("benchmark", help="train every configuration and write results")
    b.add_argument("--out", type=Path, default=Path("results"))
    b.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    b.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    b.add_argument("--quick", action="store_true", help="short training, for checking that everything runs")
    sub.add_parser("reference", help="compare PyBaMM with the exact solution only")
    s = sub.add_parser("summarize", help="rewrite summary.md and the figures from saved results")
    s.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    if args.command == "benchmark":
        run_benchmark(args.out, args.configs, args.seeds, is_quick=args.quick)
    elif args.command == "summarize":
        render(args.out)
    else:
        reference_check()


if __name__ == "__main__":
    main()
