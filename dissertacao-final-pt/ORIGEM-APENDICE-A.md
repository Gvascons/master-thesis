# Origem das tabelas do Apêndice A

Feito em 13/12/2026. As Tabelas A.1 a A.21 são geradas por `gen-apendice-a.py` (nesta pasta), que lê só artefatos versionados deste repositório e grava os blocos em `apendice-blocos/`; nenhum valor foi transcrito à mão. A A.21 era transcrita e passou a ser gerada em 13/12/2026; as linhas geradas coincidem com as anteriores, exceto o IC do online_news.

| Tabela | Conteúdo | Artefato |
|---|---|---|
| A.1 a A.3 | Métrica primária no hold-out (AUC, log-loss, RMSE), 250 combinações | `results/aggregated/test_results.csv` (colunas `roc_auc`, `log_loss`, `rmse`) |
| A.4 | Treino (mediana de `train_time_s`), ajuste (mediana de `tuning_time_s` sem o adult), latência | `test_results.csv`; `results/latency/latency_adult.csv`; `results/latency/latency_multi.csv` |
| A.5 a A.8 | Espaços de busca | `configs/models.yaml`; regime de treino em `configs/experiment.yaml` e `src/models/{xgboost,catboost}_model.py` (50 rodadas) |
| A.9 a A.20 | Hiperparâmetros escolhidos | `results/raw/<modelo>_<conjunto>.json`, campo `best_params` (216 arquivos) |
| A.21 | Retenção, CRPS e IC por conjunto | `results/distillation/paper_retention.csv` (retenção), `bootstrap_lines.csv` (CRPS do controle e do aluno, ganho e IC) e `retune_analysis.csv` (coluna `teacher_crps`, CRPS do professor) |

Conferências feitas:
- Custos batem com o cap. 4 (0,66/0,69 s; 104 a 646 s nos GBDTs; 1.117 a 2.242 s nas MLPs; 4.505 a 14.622 s na atenção; 0,33 / 7.416 / 8.645 / 43.262 µs/linha; razões 3.079 e 247.402 nos conjuntos de controle).
- A.21 contra o cap. 6: 16 retenções positivas; mediana 0,19 (hiperparâmetros herdados); 13 "vitória" no CSV = 12 claras + 1 na margem (online_news, limite inferior 0,011%; a tabela mostra o IC com duas casas, [0,01; 0,63], porque com uma ele arredonda para zero); 4 empates (3 positivos, 1 negativo); 3 derrotas; cps88wages 0,47 com ganho de 0,1%.
