"""Gera os blocos das tabelas das Seções A.1 a A.5 do Apêndice A (PT).

Lê só artefatos versionados do repositório e grava um .tex por bloco em
apendice-blocos/; os blocos foram colados em appendix/apendice-a.tex.
Uso (da raiz do repositório): uv run python dissertacao-final-pt/gen-apendice-a.py
"""
import json, math
from pathlib import Path
import pandas as pd, yaml
R = Path(__file__).resolve().parents[1]  # raiz do repositório
OUT = Path(__file__).resolve().parent / 'apendice-blocos'  # blocos .tex das Seções A.1 a A.4
OUT.mkdir(exist_ok=True)
M = [('xgboost','XGBoost'),('lightgbm','LightGBM'),('catboost','CatBoost'),('mlp','MLP'),
     ('realmlp','RealMLP'),('ft_transformer','FT-Transformer'),('saint','SAINT'),('stab','STab'),
     ('tabnet','TabNet'),('tabm','TabM'),('kan','KAN'),('tabkan','TabKAN'),('tabpfn','TabPFN'),('tabfm','TabFM')]
def tt(s): return r'\texttt{'+s.replace('_',r'\_')+'}'
def rot(s): return r'\rotatebox{90}{'+tt(s)+'}'
def br(x, d): return f'{x:.{d}f}'.replace('.', '{,}')
def thou(x, d=0):
    s = f'{x:,.{d}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')
    return s.replace(',', '{,}') if d else s
df = pd.read_csv(R/'results/aggregated/test_results.csv')
assert len(df) == 250
out = []
# ---------------- A.1
spec = [('binary','roc_auc',max,'binária','AUC, maior é melhor','tab:app-binaria','Classificação binária: AUC no \\emph{hold-out}'),
        ('multiclass','log_loss',min,'multiclasse','log-loss, menor é melhor','tab:app-multiclasse','Classificação multiclasse: log-loss no \\emph{hold-out}'),
        ('regression','rmse',min,'regressão','RMSE, menor é melhor','tab:app-regressao','Regressão: RMSE no \\emph{hold-out}')]
for task, met, best, nome, sent, lab, short in spec:
    sub = df[df.task_type == task]
    nota = " O sinal ``--'' marca as combinações estruturalmente ausentes: o \\texttt{helena} tem 100 classes, acima do limite de 10 dos modelos de fundação." if task == 'multiclass' else ''
    ds = sorted(sub.dataset.unique())
    piv = sub.pivot(index='model', columns='dataset', values=met)
    bestv = {d: best(piv[d].dropna()) for d in ds}
    t = [r'\begin{table}[htbp]', r'\centering',
         rf"""\caption[{short}]{{{short} ({sent}), por modelo e conjunto. Em negrito, o melhor de cada conjunto.{nota} Fonte: elaboração própria, a partir de \texttt{{test\_\allowbreak results.\allowbreak csv}}.}}""",
         rf'\label{{{lab}}}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{tabular}{l' + 'r'*len(ds) + '}', r'\toprule',
         r'\textbf{Modelo} & ' + ' & '.join(rot(d) for d in ds) + r' \\', r'\midrule']
    for k, name in M:
        cells = []
        for d in ds:
            v = piv.loc[k, d] if k in piv.index else float('nan')
            if pd.isna(v): cells.append('--')
            else:
                s = br(v, 4)
                cells.append(r'\textbf{'+s+'}' if v == bestv[d] else s)
        t.append(name + ' & ' + ' & '.join(cells) + r' \\')
        if k in ('catboost', 'tabkan'): t.append(r'\addlinespace[2pt]')
    t += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    out.append(('A1_'+task, '\n'.join(t)))
# ---------------- A.2
lat = pd.read_csv(R/'results/latency/latency_adult.csv').set_index('model').us_per_row
lm = pd.read_csv(R/'results/latency/latency_multi.csv')
lc = lm[lm.dataset=='credit_g'].set_index('model').us_per_row
lv = lm[lm.dataset=='cardiovascular_disease'].set_index('model').us_per_row
train = df.groupby('model').train_time_s.median()
tune = df[df.dataset!='adult'].groupby('model').tuning_time_s.median()
ntr = df.groupby('model').size()
t = [r'\begin{table}[htbp]', r'\centering',
     r'\caption[Custos por modelo]{Custos por modelo. Treino: mediana, entre os conjuntos em que o modelo opera, do tempo de treino do modelo final. Ajuste: mediana do tempo da busca de hiperparâmetros, sem o \texttt{adult} (Seção~\ref{sec:met-protocolo}). Latência: mediana de 5 passagens sobre o \emph{hold-out} inteiro, em lote, cada modelo no seu dispositivo (Seção~\ref{sec:met-custo}); o \texttt{adult} é o conjunto de referência, e os outros dois são a medição de controle. Fonte: elaboração própria, a partir de \texttt{test\_\allowbreak results.\allowbreak csv}, \texttt{latency\_\allowbreak adult.\allowbreak csv} e \texttt{latency\_\allowbreak multi.\allowbreak csv}.}',
     r'\label{tab:app-custos}', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}',
     r'\begin{tabular}{lrrrrrr}', r'\toprule',
     r' & & \multicolumn{2}{c}{\textbf{Tempo (s)}} & \multicolumn{3}{c}{\textbf{Latência (\us/linha)}} \\',
     r'\cmidrule(lr){3-4}\cmidrule(lr){5-7}',
     r'\textbf{Modelo} & \textbf{Conjuntos} & \textbf{Treino} & \textbf{Ajuste} & \texttt{adult} & \texttt{credit\_g} & \texttt{cardiovascular\_disease} \\', r'\midrule']
def lfmt(v): return thou(v, 2) if v < 1000 else thou(v, 0)
for k, name in M:
    tu = '--' if k in ('tabpfn','tabfm') else thou(tune[k], 0)
    t.append(f'{name} & {ntr[k]} & {br(train[k],2)} & {tu} & {lfmt(lat[k])} & {lfmt(lc[k])} & {lfmt(lv[k])} \\\\')
    if k in ('catboost','tabkan'): t.append(r'\addlinespace[2pt]')
t += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
out.append(('A2', '\n'.join(t)))
# ---------------- A.3
Y = yaml.safe_load(open(R/'configs/models.yaml'))
def num(v):
    if isinstance(v, bool): return str(v).lower()
    if isinstance(v, int): return thou(v, 0) if abs(v) >= 1000 else str(v)
    if v == 0: return '0'
    if abs(v) < 1e-3:
        e = int(math.floor(math.log10(abs(v)))); m = v/10**e
        return (f'10^{{{e}}}' if abs(m-1) < 1e-9 else f'{br(m,1)}\\times10^{{{e}}}')
    s = f'{v:.4f}'.rstrip('0').rstrip('.')
    return s.replace('.', '{,}')
def space(p):
    if p['type'] == 'categorical':
        vs = ['\\texttt{'+str(c).lower().replace('_','\\_')+'}' if isinstance(c,(str,bool)) else '$'+num(c)+'$' for c in p['choices']]
        return r'\{' + '; '.join(vs) + r'\}', 'cat.'
    kind = p['type'] + (', log' if p.get('log') else '')
    return f'$[{num(p["low"])};\\ {num(p["high"])}]$', kind
groups = [('GBDTs, com 100 tentativas', ['xgboost','lightgbm','catboost'], 'gbdt'),
          ('redes do tipo MLP, com 25 tentativas', ['mlp','realmlp','tabm'], 'mlp'),
          ('redes com atenção, com 25 tentativas', ['ft_transformer','saint','stab','tabnet'], 'atencao'),
          ('redes de Kolmogorov--Arnold, com 25 tentativas', ['kan','tabkan'], 'kan')]
t = []
for gname, gk, gl in groups:
    t += [r'\begin{table}[htbp]', r'\centering',
          rf"""\caption[Espaços de busca: {gname.split(',')[0]}]{{Espaços de busca de hiperparâmetros: {gname}. Fonte: elaboração própria, a partir de \texttt{{models.\allowbreak yaml}}.}}""",
          rf'\label{{tab:app-busca-{gl}}}', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}',
          r'\begin{tabular}{llll}', r'\toprule',
          r'\textbf{Modelo} & \textbf{Parâmetro} & \textbf{Tipo} & \textbf{Espaço} \\', r'\midrule']
    for i, k in enumerate(gk):
        for j, (pn, p) in enumerate(Y[k].items()):
            sp, kind = space(p)
            t.append(f'{dict(M)[k] if j==0 else ""} & {tt(pn)} & {kind} & {sp} \\\\')
        if i < len(gk)-1: t.append(r'\addlinespace[3pt]')
    t += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
keys = [k for k,_ in M if k not in ('tabpfn','tabfm')]
assert sorted(sum([g[1] for g in groups], [])) == sorted(keys)
out.append(('A3', '\n'.join(t)))
# ---------------- A.4
def hv(v):
    if isinstance(v, bool): return str(v).lower()
    if isinstance(v, str): return v.replace('_','\\_')
    if isinstance(v, int): return str(v)
    if v == 0: return '0'
    if abs(v) < 0.01:
        e = int(math.floor(math.log10(abs(v)))); m = v/10**e
        if round(m,1) >= 10: m/=10; e+=1
        return f'${br(m,1)}\\mathrm{{e}}{{{e}}}$'
    if abs(v) >= 100: return str(int(round(v)))
    return br(v, 3).replace('{,}', ',').rstrip('0').rstrip(',').replace(',', '{,}')
ds_all = sorted(df.dataset.unique(), key=lambda d: (['binary','multiclass','regression'].index(df[df.dataset==d].task_type.iloc[0]), d))
blocks = []
for k in keys:
    name = dict(M)[k]
    params = list(Y[k].keys())
    rows = []
    for d in ds_all:
        bp = json.load(open(R/f'results/raw/{k}_{d}.json'))['best_params']
        assert set(bp) == set(params), (k, d, set(bp) ^ set(params))
        rows.append(tt(d) + ' & ' + ' & '.join(hv(bp[p]) for p in params) + r' \\')
    t = [r'\begin{table}[htbp]', r'\centering',
         rf'\caption[Hiperparâmetros escolhidos: {name}]{{Hiperparâmetros escolhidos do {name}: configuração vencedora da busca em cada conjunto, a que o ajuste final usou. Fonte: elaboração própria, a partir do campo \texttt{{best\_params}} de \texttt{{{k.replace("_",r"\_")}\_\allowbreak <conjunto>.\allowbreak json}}.}}',
         rf'\label{{tab:app-hp-{k.replace("_","-")}}}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{tabular}{l' + 'r'*len(params) + '}', r'\toprule',
         r'\textbf{Conjunto} & ' + ' & '.join(rot(p) for p in params) + r' \\', r'\midrule']
    t += rows[:10] + [r'\addlinespace[2pt]'] + rows[10:13] + [r'\addlinespace[2pt]'] + rows[13:]
    t += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    blocks.append('\n'.join(t))
out.append(('A4', '\n'.join(blocks)))
# ---------------- A.5 (Tabela A.21: destilação por conjunto)
dist = R/'results/distillation'
ret = pd.read_csv(dist/'paper_retention.csv').set_index('dataset')
bl = pd.read_csv(dist/'bootstrap_lines.csv').set_index('dataset')
tch = pd.read_csv(dist/'retune_analysis.csv').set_index('dataset')
assert set(ret.index) == set(bl.index) == set(tch.index) and len(ret) == 20
def crps(v):
    if v >= 1000: return thou(v)
    if v < 1: return br(v, 4).replace('{,}', ',')
    d = 3 - int(math.floor(math.log10(v)))
    return f'{v:.{d}f}'.replace('.', ',')
def sg(v, d):
    s = f'{abs(v):.{d}f}'.replace('.', ',')
    return ('$-$' if v < 0 else '$+$') + s
def neg(v, d):
    s = f'{abs(v):.{d}f}'.replace('.', ',')
    return ('$-$' if v < 0 and float(s.replace(',', '.')) != 0 else '') + s
rows, ast = [], False
for d in ret.sort_values('ret_crps', ascending=False).index:
    lo, hi = bl.loc[d, 'gain_ci_lo'], bl.loc[d, 'gain_ci_hi']
    # com uma casa, um limite não nulo que arredonda para zero vira duas casas
    dd = 2 if any(abs(x) < 0.05 and x != 0 for x in (lo, hi)) else 1
    ic = f'[{neg(lo, dd)}; {neg(hi, dd)}]' + ('$^\\ast$' if dd == 2 else '')
    ast |= dd == 2
    nome = tt(d) + ('$^\\dagger$' if d == 'california_housing' else '')
    rows.append(' & '.join([nome, crps(bl.loc[d, 'crps_hard']), crps(bl.loc[d, 'crps_soft']),
                            crps(tch.loc[d, 'teacher_crps']), sg(bl.loc[d, 'gain_pct'], 1), ic,
                            sg(ret.loc[d, 'ret_crps'], 3)]) + r' \\')
assert ast
t = [r'\begin{table}[htbp]', r'\centering',
     r'\caption[Destilação distribucional por conjunto]{Resultado da destilação',
     r'distribucional por conjunto (média de 3 sementes), ordenado pela',
     r'retenção, com os hiperparâmetros herdados do \emph{benchmark}. Ganho:',
     r'redução relativa do CRPS sobre o controle. Retenção:',
     r'$(\mathrm{CRPS}_{\mathrm{ctrl}} - \mathrm{CRPS}_{\mathrm{dest}})/(\mathrm{CRPS}_{\mathrm{ctrl}} - \mathrm{CRPS}_{\mathrm{prof}})$.',
     r'IC por \emph{bootstrap} sobre as linhas do \emph{hold-out}. $^\dagger$Conjunto de',
     r'alvo binarizado (Tabela~\ref{tab:met-datasets}). $^\ast$Com duas casas,',
     r'porque com uma o limite inferior arredonda para zero. Fonte:',
     r'elaboração própria, a partir de \texttt{paper\_retention.csv},',
     r'\texttt{bootstrap\_lines.csv} e \texttt{retune\_analysis.csv} (CRPS do professor).}',
     r'\label{tab:destil-retencao}', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}',
     r'\begin{tabular}{lrrrrrr}', r'\toprule',
     r'\textbf{Conjunto} & \textbf{CRPS ctrl} & \textbf{CRPS dest.} & \textbf{CRPS prof.} & \textbf{Ganho (\%)} & \textbf{IC 95\% (\%)} & \textbf{Retenção} \\',
     r'\midrule'] + rows + [r'\bottomrule', r'\end{tabular}', r'\end{table}']
out.append(('A5', '\n'.join(t)))
for n, s in out: (OUT/f'{n}.tex').write_text(s)
print(ds_all); print('ok', [n for n,_ in out])
