"""Short-dissertation variant of the 14-model decision flowchart.

Differences from figures_ai1_display.fig_flowchart14 (kept fixed there for
the long dissertation and the AI-1 paper): the distillation cross-reference
is "Ch. 6"; box 2 drops "context cap" (a context overflow is handled by
subsampling, not a structural exclusion — B13/D1); and the "yes" arrows
start at the decision boxes' left edge instead of a free point (B13/D9).
Output: results/figures/decision_flowchart_14_en_short.{pdf,png}.

Long-dissertation variants (08/12/2026, same layout and box 2 without
"context cap"; distillation is Ch. 7 there): `--long` writes
decision_flowchart_14_en_long and `--long-pt` writes
decision_flowchart_14_pt_long (Portuguese text of
figures_ai1_display.fig_flowchart14_pt).

Variante da dissertação em português (13/12/2026; `--pt-dissertacao`):
mesmo leiaute, com a terminologia do texto em PT ("modelo de fundação",
"redes profundas", "ordens de grandeza") e a destilação no Cap. 6.
Saída: decision_flowchart_14_pt_dissertacao.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figures_ai1_display import save


TXT = {
    "en": dict(
        top="Tabular supervised problem",
        q1="1. Serving-latency budget critical?\n"
           "(FMs cost 4\u20135 orders of magnitude more per row)",
        r1="GBDT family\n(XGBoost / LightGBM / CatBoost)\n"
           "in distributional regression, distillation\n"
           "recovers part of the TabPFN edge at ~10\u00b2 \u00b5s/row ({ref})",
        q2="2. Architectural limits hit?\n(>10 classes)",
        r2="GBDT or DL\n(task-matched; see reversals)",
        q3="3. Auditable explanations required?\n"
           "(regulation; post-hoc attribution)",
        r3="GBDT\n(attribution-explainable,\naccepted in regulated practice)",
        r4="4. No active constraint \u2192 FOUNDATION MODEL FIRST\n"
           "TabPFN (mature) \u00b7 TabFM (frontier, v1.0.1 caveats)\n"
           "median normalized regret 0.000 @14 models (descriptive; executable:\n"
           "always-TabFM 0.000 median / 0.080 mean; always-TabPFN 0.242 median)",
        yes="yes", no="no"),
    "pt": dict(
        top="Problema tabular supervisionado",
        q1="1. Or\u00e7amento de lat\u00eancia de servi\u00e7o cr\u00edtico?\n"
           "(FMs custam 4\u20135 ordens de magnitude mais por linha)",
        r1="Fam\u00edlia GBDT\n(XGBoost / LightGBM / CatBoost)\n"
           "em regress\u00e3o distribucional, a destila\u00e7\u00e3o\n"
           "recupera parte da vantagem do TabPFN\n"
           "a ~10\u00b2 \u00b5s/linha ({ref})",
        q2="2. Limites arquiteturais atingidos?\n(>10 classes)",
        r2="GBDT ou DL\n(conforme a tarefa; ver revers\u00f5es)",
        q3="3. Explica\u00e7\u00f5es audit\u00e1veis exigidas?\n"
           "(regula\u00e7\u00e3o; atribui\u00e7\u00e3o post-hoc)",
        r3="GBDT\n(explic\u00e1vel por atribui\u00e7\u00e3o,\naceito em pr\u00e1tica regulada)",
        r4="4. Nenhuma restri\u00e7\u00e3o ativa \u2192 FOUNDATION MODEL PRIMEIRO\n"
           "TabPFN (maduro) \u00b7 TabFM (fronteira, ressalvas v1.0.1)\n"
           "regret mediano 0,000 com 14 modelos (descritivo; execut\u00e1vel:\n"
           "sempre-TabFM 0,000 mediana / 0,080 m\u00e9dia; sempre-TabPFN 0,242 mediana)",
        yes="sim", no="n\u00e3o"),
    "pt_diss": dict(
        top="Problema tabular supervisionado",
        q1="1. Or\u00e7amento de lat\u00eancia de servi\u00e7o cr\u00edtico?\n"
           "(no conjunto de refer\u00eancia, os modelos de funda\u00e7\u00e3o\n"
           "custam de 4 a 5 ordens de grandeza a mais por linha)",
        r1="Fam\u00edlia GBDT\n(XGBoost / LightGBM / CatBoost)\n"
           "em regress\u00e3o distribucional, a destila\u00e7\u00e3o\n"
           "recupera parte da vantagem do TabPFN\n"
           "a ~10\u00b2 \u00b5s/linha ({ref})",
        q2="2. Limites de arquitetura atingidos?\n(mais de 10 classes)",
        r2="GBDT ou redes profundas\n(conforme a tarefa; ver invers\u00f5es)",
        q3="3. Explica\u00e7\u00f5es audit\u00e1veis exigidas?\n"
           "(regula\u00e7\u00e3o; atribui\u00e7\u00e3o post hoc)",
        r3="GBDT\n(explic\u00e1vel por atribui\u00e7\u00e3o,\naceito em pr\u00e1tica regulada)",
        r4="4. Nenhuma restri\u00e7\u00e3o ativa \u2192 MODELO DE FUNDA\u00c7\u00c3O PRIMEIRO\n"
           "TabPFN (maduro) \u00b7 TabFM (fronteira, vers\u00e3o v1.0.1)\n"
           "regret mediano 0,000 com 14 modelos (descritivo; execut\u00e1vel:\n"
           "sempre TabFM 0,000 mediana / 0,080 m\u00e9dia; sempre TabPFN 0,242 mediana)",
        yes="sim", no="n\u00e3o"),
}


def main(ref="Ch. 6", out="decision_flowchart_14_en_short", lang="en"):
    t = TXT[lang]
    fig, ax = plt.subplots(figsize=(13, 10))
    ax.axis("off")
    ax.set_xlim(0, 1.04)
    ax.set_ylim(0.03, 1.03)

    def box(x, y, t, c="#eef"):
        ax.annotate(t, (x, y), ha="center", va="center", fontsize=12,
                    bbox=dict(boxstyle="round,pad=0.45", fc=c, ec="#333"))

    def arrow(x1, y1, x2, y2, lbl=""):
        ax.annotate("", (x2, y2), (x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#333"))
        if lbl:
            ax.text((x1 + x2) / 2 + 0.012, (y1 + y2) / 2, lbl, fontsize=12,
                    color="#a00", ha="left",
                    bbox=dict(fc="white", ec="none", pad=1.0))

    box(0.58, 0.985, t["top"])
    box(0.58, 0.86, t["q1"])
    arrow(0.58, 0.955, 0.58, 0.905)
    box(0.17, 0.68, t["r1"].format(ref=ref), "#fde")
    arrow(0.44, 0.835, 0.23, 0.745, t["yes"])
    box(0.58, 0.62, t["q2"])
    arrow(0.58, 0.815, 0.58, 0.665, t["no"])
    box(0.17, 0.46, t["r2"], "#fde")
    arrow(0.48, 0.60, 0.23, 0.50, t["yes"])
    box(0.58, 0.40, t["q3"])
    arrow(0.58, 0.575, 0.58, 0.445, t["no"])
    box(0.16, 0.24, t["r3"], "#fde")
    arrow(0.44, 0.38, 0.23, 0.295, t["yes"])
    box(0.54, 0.12, t["r4"], "#efe")
    arrow(0.58, 0.355, 0.56, 0.195, t["no"])
    save(fig, out)
    plt.close(fig)


if __name__ == "__main__":
    if "--long" in sys.argv:
        main(ref="Ch. 7", out="decision_flowchart_14_en_long")
    elif "--pt-dissertacao" in sys.argv:
        main(ref="Cap. 6", out="decision_flowchart_14_pt_dissertacao", lang="pt_diss")
    elif "--long-pt" in sys.argv:
        main(ref="Cap. 7", out="decision_flowchart_14_pt_long", lang="pt")
    else:
        main()
