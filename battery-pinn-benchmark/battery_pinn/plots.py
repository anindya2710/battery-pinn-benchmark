"""Figures for the README."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colours, in a fixed order per configuration.
COLOURS = {"A": "#E69F00", "B": "#56B4E9", "C": "#009E73", "D": "#0072B2", "E": "#0072B2", "F": "#E69F00",
           "exact": "#222222", "pybamm": "#CC79A7"}
# A refined configuration shares its parent's colour and is drawn dashed.
LINES = {"E": "--", "F": "--"}


def _style(ax):
    ax.grid(True, color="#dddddd", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def profiles(path, tau, r, exact, pinn, pybamm_tau, pybamm_c_surface, label="PINN",
             times=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """Left: radial profiles, exact and PINN. Right: surface concentration over the discharge."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for k, t in enumerate(times):
        i = int(np.argmin(np.abs(tau - t)))
        a.plot(r, exact[i], color=COLOURS["exact"], linewidth=1.5, label="exact" if k == 0 else None)
        a.plot(r[::6], pinn[i, ::6], "o", color=COLOURS["E"], markersize=4, label=label if k == 0 else None)
        a.annotate(f"t/t$_{{end}}$ = {t:g}", (r[-1], exact[i, -1]), xytext=(4, 0), textcoords="offset points",
                   fontsize=8, va="center")
    a.set_xlabel("r / R")
    a.set_ylabel("c / c$_{max}$")
    a.set_title("Concentration inside the particle", fontsize=10)
    a.set_xlim(0, 1.3)
    a.set_ylim(0.05, 0.85)
    a.legend(frameon=False, loc="lower left")
    b.plot(tau, exact[:, -1], color=COLOURS["exact"], linewidth=1.5, label="exact")
    # Alternate the markers in time so that neither series hides the other.
    b.plot(pybamm_tau[2::4], pybamm_c_surface[2::4], "s", color=COLOURS["pybamm"], markersize=3.5,
           label="PyBaMM (20 cells)")
    b.plot(tau[::4], pinn[::4, -1], "o", color=COLOURS["E"], markersize=3.5, label=label)
    b.set_xlabel("t / t$_{end}$")
    b.set_ylabel("surface c / c$_{max}$")
    b.set_title("Surface concentration during a 1C discharge", fontsize=10)
    b.legend(frameon=False)
    for ax in (a, b):
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def surface_error(path, tau, errors: dict, seed: int = 0):
    """Absolute surface error over time, one line per configuration."""
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for key, e in errors.items():
        ax.semilogy(tau[1:], np.abs(e[1:]) + 1e-12, color=COLOURS[key], linestyle=LINES.get(key, "-"),
                    linewidth=1.5, label=key)
    ax.set_xlabel("t / t$_{end}$")
    ax.set_ylabel("|error| in surface c / c$_{max}$")
    ax.set_title(f"Surface error by configuration (seed {seed})", fontsize=10)
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def training_curves(path, histories: dict, seed: int = 0):
    """Validation loss against training step, one line per configuration."""
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for key, h in histories.items():
        ax.semilogy([x["step"] for x in h], [x["validation_loss"] for x in h], color=COLOURS[key],
                    linestyle=LINES.get(key, "-"), linewidth=1.5, label=key)
    ax.set_xlabel("Adam steps, then L-BFGS iterations actually taken (E and F)")
    ax.set_ylabel("validation loss")
    ax.set_title(f"Training (seed {seed}); losses are comparable only within a formulation", fontsize=10)
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
