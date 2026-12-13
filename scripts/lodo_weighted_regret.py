#!/usr/bin/env python3
"""E2 (fase final, análise registrada em docs/desenho-melhorias-finais.md;
registro, não pré-registro; retificação de 08/12/2026):
regret multicritério ponderado das políticas fixas, @14 modelos.

Score por modelo x dataset: S = w*r_acc + (1-w)*r_lat, com r_acc = rank
normalizado [0,1] da métrica primária no dataset e r_lat = rank
normalizado da latência de inferência (proxy: medição padronizada no
adult — limitação declarada no pré-registro). Varredura w ∈ {1.0..0.0}.
Regret normalizado por política e dataset como no estudo original:
(best_in_family(S) - best_overall(S)) / (worst_overall(S) - best_overall(S)).

Saída: results/aggregated/lodo_weighted_regret.csv + figura
results/figures/lodo_weighted_regret.{png,pdf}
Uso: uv run python scripts/lodo_weighted_regret.py
Com argumento "pt-dissertacao" (13/12/2026): rótulos na terminologia da
dissertação em PT; figura lodo_weighted_regret_pt_dissertacao (CSV idêntico).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

PRIMARY = {"binary": ("roc_auc", True), "multiclass": ("log_loss", False),
           "regression": ("rmse", False)}
FAMILIES = {
    "xgboost": "GBDT", "lightgbm": "GBDT", "catboost": "GBDT",
    "ft_transformer": "DL", "tabnet": "DL", "saint": "DL", "stab": "DL",
    "tabm": "DL", "mlp": "DL", "realmlp": "DL", "kan": "DL", "tabkan": "DL",
    "tabpfn": "FM", "tabfm": "FM",
}
POLICIES = {"Always-GBDT": "GBDT", "Always-DL": "DL", "Always-FM": "FM"}
# Arvore-LODO: a familia PREDITA por dataset vem do artefato do estudo
# original (sem refit — a arvore foi treinada para prever o vencedor de
# acuracia; avaliamos essa mesma recomendacao sob o score ponderado).
WEIGHTS = np.round(np.arange(0.0, 1.0001, 0.1), 2)


def main():
    tr = pd.read_csv(REPO / "results/aggregated/test_results.csv")
    lat = pd.read_csv(REPO / "results/latency/latency_adult.csv")
    tree_pred = (pd.read_csv(REPO / "results/aggregated/lodo_validation_14.csv")
                 .set_index("dataset")["pred"])
    lat_rank = lat.set_index("model")["us_per_row"].rank()  # 1 = mais rapido
    lat_norm = (lat_rank - 1) / (len(lat_rank) - 1)         # [0,1]

    rows = []
    for ds, sub in tr.groupby("dataset"):
        task = sub.task_type.iloc[0]
        metric, higher = PRIMARY[task]
        s = sub.dropna(subset=[metric]).set_index("model")[metric]
        if len(s) < 4:
            continue
        acc_rank = s.rank(ascending=not higher)             # 1 = melhor
        acc_norm = (acc_rank - 1) / (len(acc_rank) - 1)
        for w in WEIGHTS:
            score = w * acc_norm + (1 - w) * lat_norm.reindex(acc_norm.index)
            score = score.dropna()
            fam = pd.Series({m: FAMILIES[m] for m in score.index})
            best, worst = score.min(), score.max()
            denom = (worst - best) or 1.0
            pol_fam = dict(POLICIES)
            if ds in tree_pred.index:
                pol_fam["Tree (LODO)"] = tree_pred.loc[ds]
            for pol, family in pol_fam.items():
                in_fam = score[fam == family]
                if in_fam.empty:
                    continue
                regret = (in_fam.min() - best) / denom
                rows.append({"dataset": ds, "task": task, "w_acc": w,
                             "policy": pol, "regret": round(float(regret), 6)})
    df = pd.DataFrame(rows)
    out = REPO / "results/aggregated/lodo_weighted_regret.csv"
    df.to_csv(out, index=False)

    agg = (df.groupby(["policy", "w_acc"])["regret"]
           .agg(["mean", "median"]).reset_index())
    print(agg.pivot(index="w_acc", columns="policy", values="median")
          .round(3).to_string())

    # figura: mediana do regret vs peso da acuracia (validated palette)
    COLORS = {"Always-GBDT": "#2a78d6", "Always-DL": "#eda100",
              "Always-FM": "#008300", "Tree (LODO)": "#e87ba4"}
    MARKERS = {"Always-GBDT": "o", "Always-DL": "s", "Always-FM": "^",
               "Tree (LODO)": "D"}
    import sys
    DISS = len(sys.argv) > 1 and sys.argv[1] == "pt-dissertacao"
    PT = len(sys.argv) > 1 and sys.argv[1] in ("pt", "pt-dissertacao")
    STAT_PT = {"median": "mediano", "mean": "m\u00e9dio"}
    plt.rcParams.update({"font.size": 13, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax, stat in zip(axes, ("median", "mean")):
        for pol in list(POLICIES) + ["Tree (LODO)"]:
            a = agg[agg.policy == pol].sort_values("w_acc")
            lbl = pol if not PT else {"Always-GBDT": "Sempre GBDT",
                                      "Always-DL": "Sempre redes profundas",
                                      "Always-FM": "Sempre fundação",
                                      "Tree (LODO)": "\u00c1rvore (LODO)"}[pol] if DISS else {"Always-GBDT": "Sempre-GBDT",
                                      "Always-DL": "Sempre-DL",
                                      "Always-FM": "Sempre-FM",
                                      "Tree (LODO)": "\u00c1rvore (LODO)"}[pol]
            ls = "--" if pol == "Tree (LODO)" else "-"
            zo = 4 if pol == "Always-FM" else 3
            ax.plot(a.w_acc, a[stat], ls, color=COLORS[pol],
                    lw=2.6 if pol == "Always-FM" else 2,
                    marker=MARKERS[pol], ms=7, label=lbl, zorder=zo,
                    markeredgecolor="white", markeredgewidth=0.8)
        if PT:
            ax.set_xlabel("peso do desempenho preditivo $w$  (1$-$$w$ na lat\u00eancia)"
                          if DISS else
                          "peso da acur\u00e1cia $w$  (1$-$$w$ na lat\u00eancia)")
            ax.set_ylabel(f"regret normalizado {STAT_PT[stat]}\n(14 modelos)")
            from matplotlib.ticker import FuncFormatter
            fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
            ax.xaxis.set_major_formatter(fmt)
            ax.yaxis.set_major_formatter(fmt)
        else:
            ax.set_xlabel("accuracy weight $w$  (1$-$$w$ on latency)")
            ax.set_ylabel(f"{stat} normalized regret\n(14 models)")
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlim(0, 1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=12, frameon=False, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.07))
    plt.tight_layout()
    suffix = "_pt_dissertacao" if DISS else ("_pt" if PT else "")
    for ext in ("png", "pdf"):
        fig.savefig(REPO / f"results/figures/lodo_weighted_regret{suffix}.{ext}",
                    dpi=150, bbox_inches="tight")
    print(f"\nsalvos: {out.name} + figura lodo_weighted_regret{suffix}.png|pdf")


if __name__ == "__main__":
    main()
