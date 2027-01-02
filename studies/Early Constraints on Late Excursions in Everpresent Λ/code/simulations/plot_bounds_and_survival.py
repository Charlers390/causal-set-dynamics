"""Generate the publication figure (figures/bounds_and_survival.pdf)
from the verified JSON datasets in code/data/.
"""

from __future__ import annotations

import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "code" / "data"
OUT_PDF = ROOT / "figures" / "bounds_and_survival.pdf"


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def main() -> None:
    ou_data = json.loads((DATA_DIR / "fixed_memory_bounds.json").read_text(encoding="utf-8"))
    vc_data = json.loads((DATA_DIR / "volume_clock.json").read_text(encoding="utf-8"))
    cb_data = json.loads((DATA_DIR / "reference_cone.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10.5,
        "axes.labelsize": 11.0,
        "axes.titlesize": 11.5,
        "legend.fontsize": 8.6,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "axes.linewidth": 0.85,
        "lines.linewidth": 1.7,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 5.15), constrained_layout=True)

    # Panel (a): Fixed-tau certified upper bounds & uniform-in-(alpha, tau) rational bounds
    taus = [1, 2, 4, 8, 16, 32, 64]
    scale = ou_data["divisor"]
    base_vals = [ou_data["baseline"]["fixed_tau"][str(t)] / scale for t in taus]
    rel_vals = [ou_data["relaxed"]["fixed_tau"][str(t)] / scale for t in taus]

    ax1.loglog(taus, base_vals, "o-", color="#1b4f72", ms=5.8,
               label=r"Fixed-$\tau$ (baseline: $z=10^9,\, r=0.5$)")
    ax1.loglog(taus, rel_vals, "s-", color="#b03a2e", ms=5.6,
               label=r"Fixed-$\tau$ (relaxed: $z=10^6,\, r=0.4$)")
    ax1.axhline(3.1e-9, color="#1b4f72", ls="--", lw=1.3,
                label=r"Thm. 4.4 uniform: $3.1\times 10^{-9}$")
    ax1.axhline(5.11e-6, color="#b03a2e", ls=":", lw=1.5,
                label=r"Thm. 4.4 uniform: $5.11\times 10^{-6}$")

    ax1.set_xticks(taus)
    ax1.set_xticklabels([str(t) for t in taus])
    ax1.set_xlabel(r"Log-volume memory time $\tau$")
    ax1.set_ylabel(r"Certified upper bound on $\sup_{\alpha>0}\,\mathbb{P}(\mathcal{J})$")
    ax1.set_title(r"(a) Early confinement and late excursion", pad=7)
    ax1.set_ylim(1e-40, 1e-2)
    ax1.grid(True, which="major", alpha=0.35, lw=0.6)
    ax1.grid(True, which="minor", alpha=0.14, lw=0.4)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=False,
               ncol=1, fontsize=9.5)

    # Panel (b): Nested-grid volume-clock SDE survival fraction vs step size h
    mesh = json.loads((DATA_DIR / "grid_refinement.json").read_text(encoding="utf-8"))
    assert mesh['n'] == vc_data['n']
    hs = np.array(vc_data["grid"]+[2.**-11,2.**-12], dtype=float)
    n_paths = float(vc_data["n"])
    p_i = float(cb_data["p_i"])

    styles = {
        (4.0, 0.06): ("#1b4f72", "o-", r"$\tau=4,\,\alpha=0.06$"),
        (4.0, 0.10): ("#2874a6", "s--", r"$\tau=4,\,\alpha=0.10$"),
        (1.0, 0.06): ("#b03a2e", "^-", r"$\tau=1,\,\alpha=0.06$"),
        (1.0, 0.10): ("#d35400", "d:", r"$\tau=1,\,\alpha=0.10$"),
    }

    for run in vc_data["runs"]:
        key = (float(run["tau"]), float(run["alpha"]))
        color, fmt, lbl = styles[key]
        more = next(item for item in mesh["volume"] if (item["tau"],item["alpha"]) == key)
        assert more["steps"]==[1024,2048,4096]
        assert more["rows"][0]["counts"]==run["rows"][-1]["counts"]
        rows=run["rows"]+more["rows"][1:]
        fracs = np.array([row["counts"][2] / n_paths for row in rows], dtype=float)
        ax2.semilogx(hs, fracs, fmt, color=color, ms=5.3, label=lbl)

    # Analytic upper bounds Phi(p_i / alpha) from Theorem 6.2
    ax2.axhline(normal_cdf(p_i / 0.06), color="#555555", ls="-.", lw=1.1,
                label=r"$\Phi(\Pi_i/\alpha)$ ($\alpha=0.06$)")
    ax2.axhline(normal_cdf(p_i / 0.10), color="#777777", ls=":", lw=1.2,
                label=r"$\Phi(\Pi_i/\alpha)$ ($\alpha=0.10$)")

    ax2.invert_xaxis()
    ax2.set_xticks(hs)
    ax2.set_xticklabels([rf"$2^{{-{k}}}$" for k in range(3, 13)])
    ax2.set_xlabel(r"Log-volume grid step $\Delta$ (refining left to right)")
    ax2.set_ylabel(r"Fraction reaching $a=1$ ($N=4{,}096$ paths)")
    ax2.set_title(r"(b) Expansion to the target on nested grids", pad=7)
    ax2.set_ylim(-0.04, 1.06)
    ax2.grid(True, which="major", alpha=0.35, lw=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=False,
               ncol=2, columnspacing=1.1, handlelength=2.0, fontsize=9.5)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {OUT_PDF}")


if __name__ == "__main__":
    main()
