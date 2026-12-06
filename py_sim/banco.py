"""Geração do banco em paralelo, gravação e leitura."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .caso import N_PERFIL, gerar_caso

DIAGRAMAS = ("y", "M", "V", "p")
UNID = {"y": "m", "M": "kNm", "V": "kN", "p": "kN_m"}


def _lote(args):
    semente, ids = args
    out = []
    for i in ids:
        c = gerar_caso(semente, i)
        out.append((c["meta"], c["camadas"], c["diagramas"]))
    return out


def _divisao(meta, semente, fr=(0.8, 0.1, 0.1)):
    """Treino/validação/teste por caso, estratificado por solo superficial × topo."""
    rng = np.random.default_rng([semente, 999])
    div = np.empty(len(meta), dtype=object)
    for _, g in meta.groupby(["solo_sup", "topo"]):
        idx = rng.permutation(g.index.values)
        n = len(idx)
        a, b = int(round(fr[0] * n)), int(round((fr[0] + fr[1]) * n))
        div[idx[:a]], div[idx[a:b]], div[idx[b:]] = "treino", "validacao", "teste"
    return div


def gerar_banco(n_casos, semente=2026, saida="saida", nucleos=None, tamanho_lote=20, log=print):
    os.makedirs(saida, exist_ok=True)
    nucleos = nucleos or os.cpu_count() or 1
    lotes = [(semente, list(range(i, min(i + tamanho_lote, n_casos)))) for i in range(0, n_casos, tamanho_lote)]
    t0 = time.perf_counter()
    res = []
    passo = max(1, len(lotes) // 10)
    if nucleos > 1:
        with ProcessPoolExecutor(max_workers=nucleos) as ex:
            for k, r in enumerate(ex.map(_lote, lotes)):
                res.extend(r)
                if (k + 1) % passo == 0:
                    log(f"  {len(res)}/{n_casos} casos ({time.perf_counter() - t0:.0f} s)")
    else:
        for k, l in enumerate(lotes):
            res.extend(_lote(l))
            if (k + 1) % passo == 0:
                log(f"  {len(res)}/{n_casos} casos ({time.perf_counter() - t0:.0f} s)")
    dt = time.perf_counter() - t0

    meta = pd.DataFrame([r[0] for r in res])
    meta["divisao"] = _divisao(meta, semente)
    cam = pd.DataFrame([c for r in res for c in r[1]])
    arr = {f"{k}_{UNID[k]}": np.stack([r[2][k] for r in res]) for k in DIAGRAMAS}
    np.savez_compressed(os.path.join(saida, "diagramas.npz"), z_L=np.linspace(0, 1, N_PERFIL).astype(np.float32),
                        id=meta["id"].values, L_m=meta["L_m"].values.astype(np.float32),
                        divisao=np.array(meta["divisao"].tolist(), dtype="U9"), **arr)
    meta.to_csv(os.path.join(saida, "casos.csv"), sep=";", decimal=",", index=False, float_format="%.6g")
    cam.to_csv(os.path.join(saida, "camadas.csv"), sep=";", decimal=",", index=False, float_format="%.5g")

    ok = meta["convergiu"]
    linhas = [
        f"== geração {time.strftime('%Y-%m-%d %H:%M:%S')} ==",
        f"casos: {len(meta)} | semente: {semente} | núcleos: {nucleos}",
        f"tempo: {dt:.1f} s | {len(meta) / dt:.1f} casos/s",
        f"convergiram: {ok.sum()} ({100 * ok.mean():.1f}%)",
        "topo: " + ", ".join(f"{k}: {v}" for k, v in meta["topo"].value_counts().items()),
        "solo superficial: " + ", ".join(f"{k}: {v}" for k, v in meta["solo_sup"].value_counts().items()),
        "classe p-y (L × Lc): " + ", ".join(f"{k}: {v}" for k, v in meta["classe_py"].value_counts().items()),
        "modo de Broms: " + ", ".join(f"{k}: {v}" for k, v in meta["modo_broms"].value_counts().items()),
        f"y no topo (mm): mediana {meta['y_topo_mm'].median():.1f}, p95 {meta['y_topo_mm'].quantile(0.95):.1f}"
        f" | Mmax/Mu > 1 em {100 * (meta['Mmax_Mu'] > 1).mean():.1f}% dos casos",
        "divisão: " + ", ".join(f"{k}: {v}" for k, v in meta["divisao"].value_counts().items()),
        "",
    ]
    with open(os.path.join(saida, "log_execucao.txt"), "a", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    for l in linhas:
        log(l)
    return meta, cam


def carregar(saida="saida"):
    meta = pd.read_csv(os.path.join(saida, "casos.csv"), sep=";", decimal=",")
    d = np.load(os.path.join(saida, "diagramas.npz"), allow_pickle=False)
    return meta, d
