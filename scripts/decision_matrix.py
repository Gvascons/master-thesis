"""Matriz multicritério do arcabouço de decisão (cap. 5, Tab. 5.1).

Extrai para script a célula do caderno notebooks/09_decision_framework.ipynb
que gera results/figures/decision_matrix.png, com a mesma regra:
  - cada critério quantitativo vira 1 a 3 estrelas por terço da ordenação
    dos 14 modelos (posição/14 <= 1/3: 3 estrelas; <= 2/3: 2; senão 1);
  - C1 desempenho: regret normalizado médio (binária por AUC e regressão por
    RMSE, média das duas);
  - C6 treino: mediana de train_time_s; C8 ajuste: mediana de tuning_time_s
    (TabPFN fixado em 3 estrelas, como no caderno);
  - C7 latência: us/linha no adult (results/latency/latency_adult.csv);
  - C10 robustez: pior posição por (conjunto, dobra) em fold_results.csv
    (arquivo local, reproduzível de results/raw);
  - C9 interpretabilidade: regra qualitativa por família, declarada, não
    medida (GBDT 3; atenção 2; demais redes e modelos de fundação 1).
Saída: results/aggregated/decision_matrix.csv (valores brutos e estrelas).
Uso: uv run python scripts/decision_matrix.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.enrichments import fold_robustness, normalized_regret  # noqa: E402
from src.models.factory import get_model_family  # noqa: E402

AGG = ROOT / "results" / "aggregated"
INTERP = {"gbdt": 3, "deep_learning": 1, "foundation_model": 1}
INTERP_ATTN = {"ft_transformer": 2, "tabnet": 2, "saint": 2}


def stars(series: pd.Series, model: str) -> int:
    pos = series.rank(ascending=True)[model] / len(series)  # menor é melhor
    return 3 if pos <= 1 / 3 else 2 if pos <= 2 / 3 else 1


def main() -> None:
    test = pd.read_csv(AGG / "test_results.csv")
    fold = pd.read_csv(AGG / "fold_results.csv",
                       usecols=["model", "dataset", "task_type", "fold",
                                "roc_auc", "log_loss", "rmse"])
    lat = pd.read_csv(ROOT / "results/latency/latency_adult.csv").set_index("model")["us_per_row"]
    models = sorted(test.model.unique())

    piv = test[test.task_type == "binary"].pivot(index="dataset", columns="model",
                                                 values="roc_auc").dropna(axis=1)
    reg = test[test.task_type == "regression"].pivot(index="dataset", columns="model",
                                                     values="rmse").dropna(axis=1)
    perf = pd.concat([normalized_regret(piv, True), normalized_regret(reg, False)],
                     axis=1).mean(axis=1)
    train = test.groupby("model")["train_time_s"].median()
    tune = test.groupby("model")["tuning_time_s"].median()
    tune_f = tune.reindex(models).fillna(tune.max())
    lat_f = lat.reindex(models).fillna(lat.max())
    rob = fold_robustness(fold)["worst_rank"]

    rows = []
    for m in models:
        fam = get_model_family(m)
        rows.append({
            "modelo": m, "familia": fam,
            "desempenho_regret": perf[m], "treino_s": train[m], "ajuste_s": tune[m],
            "latencia_us": lat.get(m), "pior_posicao": rob[m],
            "C1_desempenho": stars(perf, m), "C6_treino": stars(train, m),
            "C8_ajuste": 3 if m == "tabpfn" else stars(tune_f, m),
            "C7_latencia": stars(lat_f, m), "C10_robustez": stars(rob, m),
            "C9_interpretabilidade": INTERP_ATTN.get(m, INTERP[fam]),
        })
    out = pd.DataFrame(rows).set_index("modelo").loc[perf.sort_values().index]
    out.to_csv(AGG / "decision_matrix.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(out.to_string())


if __name__ == "__main__":
    main()
