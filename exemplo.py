"""Resolve um caso do banco e desenha os diagramas.

Uso: python exemplo.py --id 3 [--semente 2026]
Saída: saida/exemplo_caso.png e saida/exemplo_caso.csv
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from py_sim.caso import gerar_caso
from py_sim.estaca import LIVRE, resolver

AZUL = (21 / 255, 102 / 255, 209 / 255)
CINZA = "#666666"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=3)
    ap.add_argument("--semente", type=int, default=2026)
    ap.add_argument("--saida", default="saida")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)

    c = gerar_caso(a.semente, a.id)
    m, r, solo = c["meta"], c["resultado"], c["solo"]
    D, L, EI = m["D_m"], m["L_m"], m["EI_kNm2"]
    topo = LIVRE if m["topo"] == "livre" else 1
    fn = solo.funcao(D, m["carga"] == "ciclica")

    print(f"Caso {a.id}: estaca de {m['material']} D = {D:.2f} m, L = {L:.2f} m, EI = {EI:,.0f} kN·m², "
          f"Mu = {m['Mu_kNm']:.0f} kN·m, topo {m['topo']}, carga {m['carga']}")
    print(f"Solo: {m['descricao_solo']}")
    print(f"H = {m['H_kN']:.1f} kN, M = {m['M_kNm']:.1f} kN·m (e = {m['e_m']:.2f} m) = "
          f"{100 * m['fracao_Hu']:.0f}% de Hu (Broms generalizado: {m['Hu_kN']:.1f} kN, modo {m['modo_broms']})")
    print(f"→ y topo = {m['y_topo_mm']:.2f} mm ({100 * m['y_topo_D']:.2f}% de D), rotação = {m['rot_topo_rad']:.5f} rad")
    print(f"→ M topo = {m['M_topo_kNm']:.1f} kN·m, Mmáx = {m['Mmax_kNm']:.1f} kN·m a {m['z_Mmax_m']:.2f} m "
          f"(Mmáx/Mu = {m['Mmax_Mu']:.2f}), Vmáx = {m['Vmax_kN']:.1f} kN")
    print(f"→ Mmáx no fuste = {m['Mmax_fuste_kNm']:.1f} kN·m a {m['z_Mmax_fuste_m']:.2f} m; "
          f"deslocamento nulo a {m['z_y0_m']:.2f} m")
    print(f"→ Lc = {m['Lc_m']:.2f} m (L/Lc = {m['L_Lc']:.2f}): estaca {m['classe_py']}; "
          f"{r.n_iter} iterações, {len(r.z) - 1} trechos")

    # curva H × y (carregamento crescente até 95% de Hu)
    fr = np.linspace(0.05, 0.95, 15)
    Hs, ys = [0.0], [0.0]
    for f in fr:
        H = f * m["Hu_kN"]
        rr = resolver(L, D, EI, fn, H, H * m["e_m"], topo)
        if not rr.convergiu:
            break
        Hs.append(H)
        ys.append(rr.y_topo * 1e3)

    fig, ax = plt.subplots(1, 6, figsize=(19, 6.2))
    for k, (v, nome) in enumerate(((r.y * 1e3, "y (mm)"), (r.M, "M (kN·m)"), (r.V, "V (kN)"),
                                   (r.p, "p (kN/m)"), (r.Es / 1e3, "Es secante (MN/m²)"))):
        ax[k].plot(v, r.z, color=AZUL, lw=2)
        ax[k].axvline(0, color=CINZA, lw=0.6)
        ax[k].set_xlabel(nome)
        ax[k].invert_yaxis()
        ax[k].grid(alpha=0.3)
        for cam in solo.camadas[1:]:
            if cam.topo < L:
                ax[k].axhline(cam.topo, color=CINZA, ls="--", lw=0.8)
    ax[0].set_ylabel("profundidade z (m)")
    ax[1].plot([m["Mmax_kNm"] * np.sign(r.M[r.i_Mmax])], [m["z_Mmax_m"]], "o", color="k")
    ax[0].set_title(f"caso {a.id}: {m['topo']}, {m['carga']}", loc="left", fontsize=10)
    ax[5].plot(ys, Hs, "-o", color=AZUL, ms=3)
    ax[5].plot([m["y_topo_mm"]], [m["H_kN"]], "o", color="k", label="caso do banco")
    ax[5].axhline(m["Hu_kN"], color=CINZA, ls="--", lw=1, label="Hu (Broms generalizado)")
    ax[5].set_xlabel("y no topo (mm)")
    ax[5].set_ylabel("H (kN)")
    ax[5].legend(fontsize=8)
    ax[5].grid(alpha=0.3)
    fig.suptitle(solo.descricao(), fontsize=9)
    fig.tight_layout()
    fn_png = os.path.join(a.saida, "exemplo_caso.png")
    fig.savefig(fn_png, dpi=130)
    pd.DataFrame({"z_m": r.z, "y_mm": r.y * 1e3, "rot_rad": -r.theta, "M_kNm": r.M, "V_kN": r.V, "p_kN_m": r.p,
                  "Es_kN_m2": r.Es}).to_csv(os.path.join(a.saida, "exemplo_caso.csv"), sep=";", decimal=",",
                                             index=False, float_format="%.6g")
    print(f"Figura: {fn_png}")


if __name__ == "__main__":
    main()
