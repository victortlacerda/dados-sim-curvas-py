"""Figuras e tabelas do banco p-y (F1–F6) e surrogate de ML de referência.

Uso: python analisar.py [--saida saida]
Saídas: saida/figuras/F*.png e saida/resumo.md
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import balanced_accuracy_score, r2_score

from py_sim.banco import carregar
from py_sim.curvas_py import AREIA, ARGILA_MOLE, ARGILA_RIJA, SoloNos
from py_sim.estaca import ENGASTADO, LIVRE, resolver

AZUL = (21 / 255, 102 / 255, 209 / 255)
CORES = {"argila_mole": AZUL, "areia": "#d08a1c", "argila_rija": "#555555"}
CORES_MODO = {"curta": "#d08a1c", "intermediaria": "#888888", "longa": AZUL}


def f1_curvas(dirf):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    D = 0.6
    y = np.linspace(0, 0.15, 400)
    for z, ls in ((1.0, ":"), (3.0, "--"), (8.0, "-")):
        for cic, cor in ((False, AZUL), (True, "#d08a1c")):
            s = SoloNos([z], D, ARGILA_MOLE, 10 + 1.5 * z, 0.02, 30, 6.0 * z, True, ciclica=cic)
            ax[0].plot(y * 1e3, [s.p(np.array([v]))[0] for v in y], ls=ls, color=cor,
                       label=f"z={z:.0f} m {'cíclica' if cic else 'estática'}")
            s = SoloNos([z], D, AREIA, 0, 0, 34.0, 9.0 * z, True, ciclica=cic)
            ax[1].plot(y * 1e3, [s.p(np.array([v]))[0] for v in y], ls=ls, color=cor,
                       label=f"z={z:.0f} m {'cíclica' if cic else 'estática'}")
        s = SoloNos([z], D, ARGILA_RIJA, 120 + 3 * z, 0.005, 30, 19.0 * z, False)
        ax[2].plot(y * 1e3, [s.p(np.array([v]))[0] for v in y], ls=ls, color=AZUL, label=f"z={z:.0f} m")
    for a, t in zip(ax, ("Matlock: argila mole (su = 10 + 1,5z)", "API: areia φ = 34°, submersa",
                         "Welch & Reese: argila rija (su = 120 + 3z)")):
        a.set_title(t, fontsize=10)
        a.set_xlabel("y (mm)")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    ax[0].set_ylabel("p (kN/m)  —  D = 0,60 m")
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "F1_curvas_py.png"), dpi=130)
    plt.close(fig)


def f2_validacao():
    """Erros contra soluções fechadas (Hetényi e Matlock & Reese)."""
    EI, k, H, M = 2e5, 2e4, 100.0, 50.0
    b = (k / (4 * EI)) ** 0.25
    lin = []
    r = resolver(40, 0.6, EI, k, H, M, LIVRE, n=1000)
    lin.append(("Hetényi, livre, y0", r.y_topo, 2 * H * b / k + 2 * M * b * b / k))
    lin.append(("Hetényi, livre, θ0", -r.theta_topo, 2 * H * b * b / k + 4 * M * b ** 3 / k))
    r = resolver(40, 0.6, EI, k, H, 0, ENGASTADO, n=1000)
    lin.append(("Hetényi, engastado, y0", r.y_topo, H * b / k))
    lin.append(("Hetényi, engastado, M0", -r.M_topo, H / (2 * b)))
    nh = 5000.0
    T = (EI / nh) ** 0.2
    z = np.linspace(0, 12 * T, 2001)
    r = resolver(12 * T, 0.6, EI, nh * z, H, 0, LIVRE, n=2000)
    lin.append(("Matlock & Reese, livre, y0", r.y_topo, 2.435 * H * T ** 3 / EI))
    lin.append(("Matlock & Reese, livre, Mmáx", r.Mmax, 0.772 * H * T))
    r = resolver(12 * T, 0.6, EI, nh * z, H, 0, ENGASTADO, n=2000)
    lin.append(("Matlock & Reese, engastado, y0", r.y_topo, 0.93 * H * T ** 3 / EI))
    lin.append(("Matlock & Reese, engastado, M0", -r.M_topo, 0.93 * H * T))
    df = pd.DataFrame(lin, columns=["grandeza", "diferenças finitas", "solução fechada"])
    df["erro (%)"] = 100 * (df.iloc[:, 1] / df.iloc[:, 2] - 1)
    return df


def f3_distribuicoes(meta, dirf):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for s, g in meta.groupby("solo_sup"):
        ax[0].hist(np.log10(g["y_topo_D"] * 100), bins=40, alpha=0.55, color=CORES[s], label=s)
        ax[1].hist(g["Mmax_Mu"], bins=40, alpha=0.55, color=CORES[s], label=s)
    ax[0].set_xlabel("log10(y no topo / D em %)")
    ax[1].set_xlabel("Mmáx / Mu")
    ax[1].axvline(1, color="k", lw=0.8)
    for t, g in meta.groupby("topo"):
        ax[2].hist(g["z_Mmax_L"], bins=40, alpha=0.55, label=t, color=AZUL if t == "livre" else "#d08a1c")
    ax[2].set_xlabel("z(Mmáx) / L")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "F3_distribuicoes.png"), dpi=130)
    plt.close(fig)


def f4_curta_longa(meta, dirf):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for m, g in meta.groupby("modo_broms"):
        ax[0].scatter(g["L_Lc"], g["razao_y_yinf"], s=5, alpha=0.5, color=CORES_MODO[m], label=f"Broms: {m}")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].axvline(1, color="k", lw=0.8)
    ax[0].axhline(1.05, color="k", lw=0.6, ls="--")
    ax[0].set_xlabel("L / Lc (p-y)")
    ax[0].set_ylabel("y(L) / y(L → ∞)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, which="both")
    for t, g in meta.groupby("topo"):
        ax[1].scatter(g["Lc_m"] / g["D_m"], g["z_Mmax_fuste_m"] / g["D_m"], s=5, alpha=0.5,
                      color=AZUL if t == "livre" else "#d08a1c", label=t)
    ax[1].set_xlabel("Lc / D")
    ax[1].set_ylabel("z do Mmáx no fuste / D")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "F4_curta_longa.png"), dpi=130)
    plt.close(fig)


def f5_diagramas(meta, d, dirf):
    fig, ax = plt.subplots(1, 3, figsize=(13, 5))
    for t, cor in (("livre", AZUL), ("engastado", "#d08a1c")):
        sel = ((meta["topo"] == t) & (meta["classe_py"] == "longa")).values
        y = d["y_m"][sel] / d["y_m"][sel][:, :1]
        Mn = d["M_kNm"][sel] / meta.loc[sel, "Mmax_kNm"].values[:, None]
        for a, v in ((ax[0], y), (ax[1], Mn)):
            q = np.nanpercentile(v, [10, 50, 90], axis=0)
            a.fill_betweenx(d["z_L"], q[0], q[2], color=cor, alpha=0.2)
            a.plot(q[1], d["z_L"], color=cor, label=f"{t} (longas)")
        sel = ((meta["topo"] == t) & (meta["classe_py"] == "curta")).values
        if sel.any():
            y = d["y_m"][sel] / d["y_m"][sel][:, :1]
            q = np.nanpercentile(y, [10, 50, 90], axis=0)
            ax[2].fill_betweenx(d["z_L"], q[0], q[2], color=cor, alpha=0.2)
            ax[2].plot(q[1], d["z_L"], color=cor, label=f"{t} (curtas)")
    for a, t in zip(ax, ("y / y_topo (longas)", "M / Mmáx (longas)", "y / y_topo (curtas)")):
        a.invert_yaxis()
        a.axvline(0, color="k", lw=0.6)
        a.set_xlabel(t)
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[0].set_ylabel("z / L  (faixa: percentis 10–90)")
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "F5_diagramas_normalizados.png"), dpi=130)
    plt.close(fig)


def _atributos(meta):
    X = pd.DataFrame({
        "logL": np.log(meta["L_m"]), "logD": np.log(meta["D_m"]), "logEI": np.log(meta["EI_kNm2"]),
        "logH": np.log(meta["H_kN"]), "e": meta["e_m"], "engastado": (meta["topo"] == "engastado").astype(int),
        "ciclica": (meta["carga"] == "ciclica").astype(int), "NA": meta["NA_m"], "n_camadas": meta["n_camadas"],
        "esp_sup_L": meta["esp_sup_m"] / meta["L_m"], "gamma_sup": meta["gamma_sup"],
        "solo_sup": meta["solo_sup"].map({"argila_mole": 0, "areia": 1, "argila_rija": 2}),
        "su0": meta["su0_sup_kPa"], "dsu": meta["dsu_sup"], "phi": meta["phi_sup"], "eps50": meta["eps50_sup"],
    })
    return X


def f6_surrogate(meta, dirf):
    X = _atributos(meta)
    tr = (meta["divisao"] != "teste").values
    te = ~tr
    alvos = {"log y_topo": np.log(meta["y_topo_mm"]), "log Mmáx": np.log(meta["Mmax_kNm"]),
             "z(Mmáx no fuste)/L": meta["z_Mmax_fuste_m"] / meta["L_m"], "log rotação": np.log(meta["rot_topo_rad"].clip(1e-9))}
    linhas = []
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.3))
    for k, (nome, yv) in enumerate(alvos.items()):
        mask = np.isfinite(yv).to_numpy().copy()
        if nome == "log rotação":
            mask &= (meta["topo"] == "livre").values
        mdl = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, random_state=0)
        mdl.fit(X[tr & mask], yv[tr & mask])
        pr = mdl.predict(X[te & mask])
        yt = yv[te & mask].values
        r2 = r2_score(yt, pr)
        extra = f"{100 * np.median(np.abs(np.exp(pr - yt) - 1)):.1f}%" if nome.startswith("log") else \
            f"{np.median(np.abs(pr - yt)):.3f}"
        linhas.append((nome, r2, extra))
        ax[k].scatter(yt, pr, s=5, alpha=0.5, color=AZUL)
        lo, hi = np.min(yt), np.max(yt)
        ax[k].plot([lo, hi], [lo, hi], "k", lw=0.8)
        ax[k].set_title(f"{nome}: R² = {r2:.3f}", fontsize=10)
        ax[k].set_xlabel("p-y (verdade)")
        ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("surrogate (teste)")
    fig.tight_layout()
    fig.savefig(os.path.join(dirf, "F6_surrogate.png"), dpi=130)
    plt.close(fig)
    # classe curta × longa
    ok = meta["classe_py"].isin(["curta", "longa"]).values
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, class_weight="balanced", random_state=0)
    clf.fit(X[tr & ok], meta.loc[tr & ok, "classe_py"])
    ac_ml = balanced_accuracy_score(meta.loc[te & ok, "classe_py"], clf.predict(X[te & ok]))
    broms = meta["modo_broms"].replace({"intermediaria": "curta"})
    ac_broms = balanced_accuracy_score(meta.loc[te & ok, "classe_py"], broms[te & ok])
    return linhas, ac_ml, ac_broms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="saida")
    a = ap.parse_args()
    dirf = os.path.join(a.saida, "figuras")
    os.makedirs(dirf, exist_ok=True)
    meta, d = carregar(a.saida)
    meta = meta[meta["convergiu"]].reset_index(drop=True)
    print("F1 curvas p-y...")
    f1_curvas(dirf)
    print("F2 validação...")
    val = f2_validacao()
    print("F3 distribuições...")
    f3_distribuicoes(meta, dirf)
    print("F4 curta × longa...")
    f4_curta_longa(meta, dirf)
    print("F5 diagramas normalizados...")
    ids_ok = set(meta["id"])
    keep = np.array([i in ids_ok for i in d["id"]])
    dd = {k: d[k][keep] if d[k].ndim and d[k].shape[0] == len(keep) else d[k] for k in d.files}
    dd["z_L"] = d["z_L"]
    f5_diagramas(meta, dd, dirf)
    print("F6 surrogate (gradient boosting)...")
    linhas, ac_ml, ac_broms = f6_surrogate(meta, dirf)

    ct = pd.crosstab(meta["modo_broms"], meta["classe_py"])
    md = ["# Resumo do banco p-y", "", f"Casos convergidos: {len(meta)}", "",
          "## F2. Verificação contra soluções fechadas", "", val.to_markdown(index=False, floatfmt=".4g"), "",
          "## Rótulos", "", meta[["y_topo_mm", "y_topo_D", "rot_topo_rad", "Mmax_kNm", "z_Mmax_L", "Mmax_Mu",
                                   "Lc_m", "L_Lc"]].describe().T.to_markdown(floatfmt=".4g"), "",
          "## Curta × longa: Broms generalizado (linhas) × critério de deslocamento p-y (colunas)", "",
          ct.to_markdown(), "",
          "## F6. Surrogate (gradient boosting, conjunto de teste)", "",
          pd.DataFrame(linhas, columns=["alvo", "R²", "erro mediano"]).to_markdown(index=False, floatfmt=".3f"), "",
          f"Classe curta/longa (p-y): acerto balanceado do classificador = {100 * ac_ml:.1f}% ; "
          f"usando o modo de Broms como previsão = {100 * ac_broms:.1f}%", ""]
    with open(os.path.join(a.saida, "resumo.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
