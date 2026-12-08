#!/usr/bin/env python3
"""Calibration (reliability) figure for the paper — Fig. 2.

Empirical coverage P(y <= q_tau(x)) vs nominal tau on the benchmark
hold-out, for: teacher (TabPFN), distilled quantile student (soft), and the
hard-label control — on california_housing and cpu_activity (cpu_activity
replaced year_prediction; see DATASETS below). Perfect calibration = diagonal.
Recomputes seed-0 students from the cached OOF targets (cheap) and the
teacher's hold-out quantiles (GPU minutes).

Palette: slots 1-3 of the validated reference order (teacher blue, distilled
magenta, control green? — order fixed by identity: teacher #2a78d6,
distilled #e87ba4, control #1baf7a per the pareto figure's identity map);
markers distinct; diagonal in muted gray.

Usage: PYTORCH_ALLOC_CONF=expandable_segments:True uv run python scripts/plot_calibration.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from distill import (QUANTILES, OOF_DIR, fit_teacher, fit_xgb_quant_hard,
                     fit_xgb_quant_soft, free_teacher, load_xgb_params,
                     make_teacher, ordinal_encode, prep_pool, sort_quantiles,
                     teacher_predict)
from src.utils.config import load_experiment_config
from src.utils.reproducibility import set_seed

# year_prediction trocado por cpu_activity: mesma mensagem (retencao forte,
# +0.50) a 1/50 do custo — a passada do teacher@50k no year excedeu o
# time-box (>2h). Decisao documentada.
DATASETS = ["california_housing", "cpu_activity"]
LABELS = {
    "pt": {"teacher": "TabPFN (teacher)",
           "distilled": "Aluno-quantil destilado",
           "control": "Aluno-quantil (controle)",
           "xlabel": "quantil nominal \u03c4",
           "ylabel": "cobertura emp\u00edrica P(y \u2264 q_\u03c4)",
           "suptitle": ("Calibra\u00e7\u00e3o no hold-out: o aluno destilado \u00e9 o mais "
                        "pr\u00f3ximo da diagonal \u2014 mas no california promete 80% "
                        "e cobre 60% (PICP80 0,596); o passo conformal corrige"),
           "suffix": ""},
    "pt_diss": {"teacher": "TabPFN (professor)",
           "distilled": "Aluno-quantil destilado",
           "control": "Aluno-quantil (controle)",
           "xlabel": "quantil nominal \u03c4",
           "ylabel": "cobertura emp\u00edrica P(y \u2264 q_\u03c4)",
           "suptitle": None,  # a legenda LaTeX carrega o titulo
           "suffix": "_pt"},
    "en": {"teacher": "TabPFN (teacher)",
           "distilled": "Distilled quantile student",
           "control": "Quantile student (control)",
           "xlabel": "nominal quantile \u03c4",
           "ylabel": "empirical coverage P(y \u2264 q_\u03c4)",
           "suptitle": None,  # the LaTeX caption carries the title
           "suffix": "_en"},
}
STYLE = {  # same identity colors as the Pareto figure
    "teacher":   ("#2a78d6", "o"),
    "distilled": ("#e87ba4", "*"),
    "control":   ("#1baf7a", "D"),
}


def coverage_curve(Q, y):
    return [float(np.mean(y <= Q[:, k])) for k in range(len(QUANTILES))]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="pt", choices=["pt", "en", "pt_diss"])
    args = ap.parse_args()
    L = LABELS[args.lang]
    exp_cfg = load_experiment_config()
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(5.2 * len(DATASETS), 4.6))
    qcols = [f"q{int(t*100):02d}" for t in QUANTILES]

    for ax, ds in zip(np.atleast_1d(axes), DATASETS):
        X_pool, y_pool, X_test, y_test, info = prep_pool(ds, exp_cfg)
        Xp, Xt = ordinal_encode(X_pool, X_test)
        oof = pd.read_parquet(OOF_DIR / f"tabpfn_{ds}.parquet")
        # params tunados: core em results/raw; datasets da extensao CTR23 em
        # results/distillation/extension
        try:
            params = load_xgb_params(ds)
        except FileNotFoundError:
            import json
            p = REPO / "results/distillation/extension" / f"xgboost_{ds}.json"
            params = json.loads(p.read_text()).get("best_params", {}) or {}

        curves = {}
        model = make_teacher("auto")
        fit_teacher(model, Xp, y_pool)
        _, Qt = teacher_predict(model, Xt, batch=500)
        free_teacher(model)
        curves["teacher"] = coverage_curve(Qt, y_test)

        set_seed(0)
        m = fit_xgb_quant_soft(Xp, oof[qcols].to_numpy(), params, 0)
        curves["distilled"] = coverage_curve(sort_quantiles(np.asarray(m.predict(Xt))), y_test)
        set_seed(0)
        m = fit_xgb_quant_hard(Xp, y_pool, params, 0)
        curves["control"] = coverage_curve(sort_quantiles(np.asarray(m.predict(Xt))), y_test)

        ax.plot([0, 1], [0, 1], "--", color="#9a9a92", lw=1.2, zorder=1)
        for key, (color, marker) in STYLE.items():
            ms = 11 if marker == "*" else 6
            ax.plot(QUANTILES, curves[key], "-", color=color, lw=2,
                    marker=marker, ms=ms, label=L[key], zorder=3,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.set_title(ds, fontsize=14)
        ax.set_xlabel(L["xlabel"], fontsize=13)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.tick_params(labelsize=13)
    np.atleast_1d(axes)[0].set_ylabel(L["ylabel"], fontsize=13)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=12, frameon=False, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, -0.06))
    if args.lang == "pt_diss":
        from matplotlib.ticker import FuncFormatter
        fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
        import numpy as _np
        for ax in _np.atleast_1d(axes).ravel():
            ax.yaxis.set_major_formatter(fmt)
            ax.xaxis.set_major_formatter(fmt)
    if L["suptitle"]:
        fig.suptitle(L["suptitle"], fontsize=12)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(REPO / f"results/figures/calibration_distill{L['suffix']}.{ext}",
                    dpi=150, bbox_inches="tight")
    print(f"figura salva: results/figures/calibration_distill{L['suffix']}.png|pdf")


if __name__ == "__main__":
    main()
