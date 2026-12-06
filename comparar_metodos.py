"""Métodos simplificados × p-y em todos os casos do banco: razões de erro e mapas.

Uso: python comparar_metodos.py [--saida saida] [--todos]
     --todos: usa também os casos com 2 ou 3 camadas nos mapas (padrão: só os homogêneos)

Saídas: saida/metodos.csv (um caso por linha, com as razões), saida/figuras/G1–G6 e saida/resumo_metodos.md
Razão = método / p-y.  > 1: o método superestima (deslocamento, momento, profundidade ou carga última).
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from py_sim.banco import carregar
from py_sim.metodos import NOME_VARIANTE, VARIANTES, metodos_caso

AZUL = (21 / 255, 102 / 255, 209 / 255)
CORES = {"argila_mole": AZUL, "areia": "#d08a1c", "argila_rija": "#555555"}
NIVEIS = [0, 0.2, 0.4, 0.6, 0.8]
BINS_LT = [0, 2, 3, 4, 6, 10, 1e3]


def calcular(meta):
    t0 = time.perf_counter()
    rows = [metodos_caso(r) for _, r in meta.iterrows()]
    m = pd.DataFrame(rows)
    df = meta.merge(m, on="id")
    y = df["y_topo_mm"] / 1e3
    for v in VARIANTES:
        # elástico "do solo": nh (areia, argila mole) ou Hetényi (argila rija)
        for g in ("y0", "rot", "Mmax", "zMmax", "Mf", "zMf"):
            df[f"{g}_el_{v}"] = df[f"{g}_nh_{v}"].fillna(df[f"{g}_het_{v}"])
        df[f"r_y0_{v}"] = df[f"y0_el_{v}"] / y
        df[f"r_rot_{v}"] = np.where(df["topo"] == "livre", df[f"rot_el_{v}"] / df["rot_topo_rad"], np.nan)
        df[f"r_Mmax_{v}"] = df[f"Mmax_el_{v}"] / df["Mmax_kNm"]
        # profundidade: topo livre usa o Mmáx; engastado usa o pico do fuste
        livre = df["topo"] == "livre"
        df[f"r_zM_{v}"] = np.where(livre, df[f"zMmax_el_{v}"] / df["z_Mmax_m"].where(df["z_Mmax_m"] > 0),
                                   df[f"zMf_el_{v}"] / df["z_Mmax_fuste_m"].where(df["z_Mmax_fuste_m"] > 0))
        df[f"L_T_{v}"] = df["L_m"] / df[f"T_{v}_m"]
        if f"y0_miche_{v}" in df:
            df[f"r_y0_miche_{v}"] = df[f"y0_miche_{v}"] / y
            df[f"r_Mmax_miche_{v}"] = df[f"Mmax_miche_{v}"] / df["Mmax_kNm"]
    df["r_Hu_broms"] = df["Hu_broms_kN"] / df["Hu_kN"]
    print(f"  {len(df)} casos em {time.perf_counter() - t0:.1f} s")
    return df


def _faixas(x, r, bins):
    c = pd.cut(x, bins)
    g = pd.Series(np.log(r)).groupby(c, observed=True)
    q = g.quantile([0.1, 0.5, 0.9]).unstack()
    meio = np.array([0.5 * (i.left + i.right) if np.isfinite(i.right) and i.right < 1e3 else i.left * 1.3
                     for i in q.index])
    return meio, np.exp(q[0.1].values), np.exp(q[0.5].values), np.exp(q[0.9].values), g.size().values


def _painel(ax, df, xcol, rcol, bins, xlabel, titulo, logx=False):
    for s, g in df.groupby("solo_sup"):
        ok = np.isfinite(g[rcol]) & (g[rcol] > 0)
        if ok.sum() < 10:
            continue
        ax.scatter(g.loc[ok, xcol], g.loc[ok, rcol], s=3, alpha=0.15, color=CORES[s])
        x, p10, p50, p90, n = _faixas(g.loc[ok, xcol], g.loc[ok, rcol], bins)
        ax.plot(x, p50, "-o", color=CORES[s], ms=4, lw=2, label=s)
        ax.fill_between(x, p10, p90, color=CORES[s], alpha=0.15)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_title(titulo, fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)


def figuras(df, dirf):
    # G1: y0 × nível de carga
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.6), sharey=True)
    ax = ax.ravel()
    for a, v in zip(ax, VARIANTES):
        _painel(a, df, "fracao_Hu", f"r_y0_{v}", NIVEIS, "nível de carga H / Hu",
                f"y0 elástico / y0 p-y — {NOME_VARIANTE[v]}")
    ax[0].set_ylabel("razão (log)")
    ax[2].set_ylabel("razão (log)")
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "G1_y0_nivel_carga.png"), dpi=130)
    plt.close(fig)
    # G2: y0 × L/T
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.6), sharey=True)
    ax = ax.ravel()
    for a, v in zip(ax, VARIANTES):
        _painel(a, df, f"L_T_{v}", f"r_y0_{v}", BINS_LT, "L/T (nh) ou L/R (Hetényi)", f"y0 / y0 p-y — {NOME_VARIANTE[v]}", True)
        a.axvspan(0.1, 2, color="k", alpha=0.05)
        a.axvline(4, color="k", ls="--", lw=0.6)
        a.set_xlim(left=max(0.3, df[f"L_T_{v}"].min() * 0.9))
    ax[0].set_ylabel("razão (log)")
    ax[2].set_ylabel("razão (log)")
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "G2_y0_L_T.png"), dpi=130)
    plt.close(fig)
    # G3: Mmáx
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    _painel(ax[0], df, "fracao_Hu", "r_Mmax_tab", NIVEIS, "nível de carga H / Hu", "Mmáx elástico (tabelado) / p-y")
    _painel(ax[1], df, "L_T_tab", "r_Mmax_tab", BINS_LT, "L/T ou L/R", "Mmáx elástico (tabelado) / p-y", True)
    ax[0].set_ylabel("razão (log)")
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "G3_Mmax.png"), dpi=130)
    plt.close(fig)
    # G4: profundidade do Mmáx
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for a, t in zip(ax, ("livre", "engastado")):
        _painel(a, df[df["topo"] == t], "fracao_Hu", "r_zM_tab", NIVEIS, "nível de carga H / Hu",
                f"z(Mmáx) elástico / p-y — topo {t}" + (" (pico no fuste)" if t == "engastado" else ""))
    ax[0].set_ylabel("razão (log)")
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "G4_profundidade_Mmax.png"), dpi=130)
    plt.close(fig)
    # G5: Hu Broms clássico / generalizado
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    grupos = [(s, t) for s in ("areia", "argila_mole", "argila_rija") for t in ("livre", "engastado")]
    dados = [np.log(df[(df.solo_sup == s) & (df.topo == t)]["r_Hu_broms"].clip(1e-3)) for s, t in grupos]
    bp = ax[0].boxplot(dados, whis=(10, 90), showfliers=False, patch_artist=True)
    for b, (s, _) in zip(bp["boxes"], grupos):
        b.set_facecolor(CORES[s])
        b.set_alpha(0.5)
    ax[0].set_xticks(range(1, len(grupos) + 1), [f"{s}\n{t}" for s, t in grupos], fontsize=7)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_ylabel("ln(Hu Broms clássico / Hu com p_lim do p-y)")
    ax[0].set_title("Carga última (caixa: 25–75%; hastes: 10–90%)", fontsize=10)
    ax[0].grid(alpha=0.3)
    _painel(ax[1], df, "L_D", "r_Hu_broms", [0, 6, 10, 15, 25, 40, 60], "L/D", "Hu Broms clássico / generalizado")
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "G5_Hu_broms.png"), dpi=130)
    plt.close(fig)
    # G6: mapa de erro (mediana de y0 tab / p-y) em L/T × nível de carga
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for a, s in zip(ax, ("areia", "argila_mole", "argila_rija")):
        g = df[df.solo_sup == s]
        tab = g.groupby([pd.cut(g["L_T_tab"], BINS_LT), pd.cut(g["fracao_Hu"], NIVEIS)], observed=False)["r_y0_tab"]
        med = tab.median().unstack()
        cnt = tab.size().unstack()
        val = np.log2(med.values.astype(float))
        im = a.imshow(val.T, origin="lower", cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
        for i in range(val.shape[0]):
            for j in range(val.shape[1]):
                if cnt.values[i, j] >= 5:
                    a.text(i, j, f"{med.values[i, j]:.2f}\n(n={cnt.values[i, j]})", ha="center", va="center", fontsize=6.5,
                           color="white" if abs(val[i, j]) > 2 else "black")
        a.set_xticks(range(len(med.index)), [str(i).replace("1000.0", "∞") for i in med.index], fontsize=7, rotation=30)
        a.set_yticks(range(len(med.columns)), [str(c) for c in med.columns], fontsize=7)
        a.set_xlabel("L/T (nh) ou L/R (Hetényi)")
        a.set_title(f"{s}: mediana y0 tabelado / p-y", fontsize=10)
    ax[0].set_ylabel("nível de carga H / Hu")
    fig.colorbar(im, ax=ax, label="log2(razão)  (vermelho: método superestima)")
    fig.savefig(os.path.join(dirf, "G6_mapa_erro_y0.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def g7_variantes(df, dirf):
    """Mediana de y0 / p-y por nível de carga: as quatro rigidezes lado a lado, um painel por solo."""
    estilos = {"tab": ("k", "-"), "cal": (AZUL, "--"), "ur": (AZUL, "-"), "e0": ("#d08a1c", "-")}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for a, s in zip(ax, ("areia", "argila_mole", "argila_rija")):
        g = df[df.solo_sup == s]
        for v in VARIANTES:
            ok = np.isfinite(g[f"r_y0_{v}"]) & (g[f"r_y0_{v}"] > 0)
            x, p10, p50, p90, _ = _faixas(g.loc[ok, "fracao_Hu"], g.loc[ok, f"r_y0_{v}"], NIVEIS)
            cor, ls = estilos[v]
            a.plot(x, p50, ls, marker="o", color=cor, ms=4, lw=2, label=NOME_VARIANTE[v])
            a.fill_between(x, p10, p90, color=cor, alpha=0.07)
        a.axhline(1, color="k", lw=0.8)
        a.set_yscale("log")
        a.set_title(s, fontsize=10)
        a.set_xlabel("nível de carga H / Hu")
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    ax[0].set_ylabel("y0 elástico / y0 p-y (mediana; faixa 10–90%)")
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "G7_variantes_modulo.png"), dpi=130)
    plt.close(fig)


def _q(x):
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < 5:
        return "—"
    return f"{np.median(x):.2f} ({np.quantile(x, 0.1):.2f}–{np.quantile(x, 0.9):.2f})"


def resumo(df, df_todos, saida):
    lin = []
    for s in ("areia", "argila_mole", "argila_rija"):
        g = df[df.solo_sup == s]
        nome = "nh + Matlock & Reese" if s != "argila_rija" else "Hetényi (k constante)"
        for v in VARIANTES:
            lin.append({"solo": s, "método": f"{nome}, {NOME_VARIANTE[v]}",
                        "n": len(g), "y0": _q(g[f"r_y0_{v}"]), "rotação (livre)": _q(g[f"r_rot_{v}"]),
                        "Mmáx": _q(g[f"r_Mmax_{v}"]), "z(Mmáx)": _q(g[f"r_zM_{v}"])})
            if f"r_y0_miche_{v}" in g and s != "argila_rija":
                gm = g[np.isfinite(g[f"r_y0_miche_{v}"]) & (g[f"L_T_{v}"] >= 4)]
                lin.append({"solo": s, "método": f"Miche (livre, e = 0, L/T ≥ 4), {NOME_VARIANTE[v]}",
                            "n": len(gm), "y0": _q(gm[f"r_y0_miche_{v}"]), "rotação (livre)": "—",
                            "Mmáx": _q(gm[f"r_Mmax_miche_{v}"]), "z(Mmáx)": "—"})
    t1 = pd.DataFrame(lin)
    hu = []
    for (s, t), g in df.groupby(["solo_sup", "topo"]):
        hu.append({"solo": s, "topo": t, "n": len(g), "Hu Broms clássico / generalizado": _q(g["r_Hu_broms"])})
    t2 = pd.DataFrame(hu)
    ct = pd.crosstab(df["modo_broms_classico"], df["classe_py"])
    blocos = []
    for v in VARIANTES:
        t = df.groupby(["solo_sup", pd.cut(df["fracao_Hu"], NIVEIS)], observed=True)[f"r_y0_{v}"].median().unstack()
        t.columns = [str(c) for c in t.columns]
        t.insert(0, "rigidez", NOME_VARIANTE[v])
        blocos.append(t.reset_index())
    nivel = pd.concat(blocos).sort_values(["solo_sup"], kind="stable").set_index(["solo_sup", "rigidez"])

    md = ["# Métodos simplificados × p-y", "",
          f"Casos nos mapas: {len(df)} (homogêneos) de {len(df_todos)} no banco. Razão = método / p-y; "
          "mediana (percentis 10–90).", "",
          "## y0, rotação, Mmáx e profundidade do Mmáx", "", t1.to_markdown(index=False), "",
          "## Mediana de y0 / p-y por nível de carga H/Hu (as quatro rigidezes)", "", nivel.to_markdown(floatfmt=".2f"), "",
          "## Carga última: Broms clássico / Broms generalizado (p_lim das curvas p-y)", "",
          t2.to_markdown(index=False), "",
          "## Modo de Broms clássico (linhas) × classe pelo p-y (colunas)", "", ct.to_markdown(), "",
          "## Todos os casos (inclui 2 e 3 camadas, com os parâmetros da camada superficial)", "",
          pd.DataFrame([{"solo": s, "y0 tab": _q(g["r_y0_tab"]), "y0 E50": _q(g["r_y0_cal"]),
                         "y0 Eur": _q(g["r_y0_ur"]), "y0 E0": _q(g["r_y0_e0"]), "Mmáx tab": _q(g["r_Mmax_tab"]), "Hu Broms": _q(g["r_Hu_broms"])}
                        for s, g in df_todos.groupby("solo_sup")]).to_markdown(index=False), ""]
    with open(os.path.join(saida, "resumo_metodos.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="saida")
    ap.add_argument("--todos", action="store_true")
    a = ap.parse_args()
    dirf = os.path.join(a.saida, "figuras")
    os.makedirs(dirf, exist_ok=True)
    meta, _ = carregar(a.saida)
    meta = meta[meta["convergiu"]].reset_index(drop=True)
    print("Calculando os métodos simplificados...")
    df_todos = calcular(meta)
    cols = [c for c in df_todos.columns if c not in meta.columns or c == "id"]
    df_todos[cols].to_csv(os.path.join(a.saida, "metodos.csv"), sep=";", decimal=",", index=False, float_format="%.6g")
    df = df_todos if a.todos else df_todos[df_todos["n_camadas"] == 1]
    print("Figuras G1–G6...")
    figuras(df, dirf)
    g7_variantes(df, dirf)
    resumo(df, df_todos, a.saida)


if __name__ == "__main__":
    main()
