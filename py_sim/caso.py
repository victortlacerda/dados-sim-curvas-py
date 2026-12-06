"""Sorteio e solução de um caso (estaca + solo + carga). Cada caso é refeito por gerar_caso(semente, id)."""
import time

import numpy as np

from .capacidade import capacidade_broms, comprimento_critico, perfil_p_lim
from .curvas_py import AREIA, ARGILA_MOLE, ARGILA_RIJA, eps50_tipico
from .estaca import ENGASTADO, LIVRE, resolver
from .solo import Camada, PerfilSolo

N_PERFIL = 101  # pontos dos diagramas gravados, em z/L de 0 a 1
DIAM_CONCRETO = np.array([0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00, 1.20, 1.50])
NOMES_TIPO = {ARGILA_MOLE: "argila_mole", AREIA: "areia", ARGILA_RIJA: "argila_rija"}


def _loguni(rng, a, b):
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


def sortear_estaca(rng):
    if rng.random() < 0.7:
        D = float(rng.choice(DIAM_CONCRETO))
        fck = rng.uniform(20.0, 40.0)                      # MPa
        Ec = 5600.0 * np.sqrt(fck) * 1e3                   # kPa (Eci, NBR 6118)
        psi = rng.uniform(0.35, 1.0)                       # rigidez efetiva (fissuração)
        EI = psi * Ec * np.pi * D ** 4 / 64.0
        kappa = rng.uniform(0.04, 0.10)                    # Mu ≈ κ·fck·D³ (taxa de armadura ~0,5–2%)
        Mu = kappa * fck * 1e3 * D ** 3
        return dict(material="concreto", D=D, EI=EI, Mu=Mu, fck_MPa=fck, E_GPa=Ec / 1e6, psi=psi, kappa=kappa,
                    t_mm=np.nan, fy_MPa=np.nan)
    D = rng.uniform(0.15, 1.0)
    t = max(D / rng.uniform(30.0, 100.0), 0.00635)
    Di = D - 2 * t
    fy = rng.uniform(250.0, 355.0)
    EI = 200e6 * np.pi * (D ** 4 - Di ** 4) / 64.0
    Mu = fy * 1e3 * (D ** 3 - Di ** 3) / 6.0               # momento de plastificação do tubo
    return dict(material="aco", D=D, EI=EI, Mu=Mu, fck_MPa=np.nan, E_GPa=200.0, psi=1.0, kappa=np.nan,
                t_mm=t * 1e3, fy_MPa=fy)


def sortear_solo(rng, L):
    na = rng.uniform(0.0, 6.0)
    nc = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
    topos = np.sort(rng.uniform(0.15 * L, 0.85 * L, nc - 1)) if nc > 1 else np.array([])
    limites = np.concatenate([[0.0], topos, [1e4]])
    camadas = []
    for i in range(nc):
        tipo = int(rng.choice([ARGILA_MOLE, AREIA, ARGILA_RIJA], p=[0.35, 0.40, 0.25]))
        topo, base = float(limites[i]), float(limites[i + 1])
        if tipo == ARGILA_MOLE:
            su0 = rng.uniform(2.0, 20.0) if i == 0 else rng.uniform(8.0, 35.0)
            dsu = rng.uniform(0.5, 2.0)
            su_ref = su0 + dsu * min(base - topo, 10.0) / 2
            c = Camada(tipo, topo, base, gamma=rng.uniform(13.0, 17.0), su0=su0, dsu=dsu,
                       eps50=float(eps50_tipico(su_ref)) * rng.uniform(0.7, 1.3))
        elif tipo == AREIA:
            c = Camada(tipo, topo, base, gamma=rng.uniform(17.0, 20.5), phi=rng.uniform(28.0, 40.0))
        else:
            su0 = rng.uniform(50.0, 250.0)
            c = Camada(tipo, topo, base, gamma=rng.uniform(18.0, 21.0), su0=su0, dsu=rng.uniform(0.0, 5.0),
                       eps50=float(eps50_tipico(su0)) * rng.uniform(0.7, 1.3))
        camadas.append(c)
    return PerfilSolo(camadas, na=na, J=0.5)


def gerar_caso(semente, id_caso, calcular_Lc=True):
    rng = np.random.default_rng(np.random.SeedSequence([semente, id_caso]))
    t0 = time.perf_counter()
    est = sortear_estaca(rng)
    D = est["D"]
    for _ in range(100):
        L = _loguni(rng, 4.0 * D, 60.0 * D)
        if 2.0 <= L <= 40.0:
            break
    L = float(np.clip(L, 2.0, 40.0))
    solo = sortear_solo(rng, L)
    topo = LIVRE if rng.random() < 0.55 else ENGASTADO
    ciclica = rng.random() < 0.30
    e = 0.0 if (topo == ENGASTADO or rng.random() < 0.35) else _loguni(rng, 0.2, 10.0)
    fn = solo.funcao(D, ciclica)

    zc, pl = perfil_p_lim(fn, L)
    cap = capacidade_broms(zc, pl, est["Mu"], topo, e)
    f = rng.uniform(0.05, 0.80)
    H = f * cap["Hu"]
    M = H * e

    r = resolver(L, D, est["EI"], fn, H, M, topo)
    if calcular_Lc and r.convergiu:
        Lc, y_inf, razao = comprimento_critico(L, D, est["EI"], fn, H, M, topo)
    else:
        Lc, y_inf, razao = np.nan, np.nan, np.nan
    Mf, zMf = r.Mmax_fuste()

    zq = np.linspace(0.0, L, N_PERFIL)
    diag = {k: np.interp(zq, r.z, v).astype(np.float32) for k, v in
            (("y", r.y), ("M", r.M), ("V", r.V), ("p", r.p))}

    c0 = solo.camadas[0]
    meta = dict(
        id=id_caso, semente=semente,
        # estaca
        material=est["material"], L_m=L, D_m=D, L_D=L / D, EI_kNm2=est["EI"], Mu_kNm=est["Mu"],
        fck_MPa=est["fck_MPa"], E_GPa=est["E_GPa"], psi_fissuracao=est["psi"], kappa_Mu=est["kappa"],
        t_mm=est["t_mm"], fy_MPa=est["fy_MPa"],
        # solo
        n_camadas=len(solo.camadas), solo_sup=NOMES_TIPO[c0.tipo], esp_sup_m=min(c0.base, L),
        su0_sup_kPa=c0.su0 if c0.tipo != AREIA else np.nan, dsu_sup=c0.dsu if c0.tipo != AREIA else np.nan,
        phi_sup=c0.phi if c0.tipo == AREIA else np.nan, eps50_sup=c0.eps50 if c0.tipo != AREIA else np.nan,
        gamma_sup=c0.gamma, NA_m=solo.na, descricao_solo=solo.descricao(),
        # carga
        topo="livre" if topo == LIVRE else "engastado", carga="ciclica" if ciclica else "estatica",
        e_m=e, H_kN=H, M_kNm=M, fracao_Hu=f,
        # Broms generalizado
        Hu_kN=cap["Hu"], modo_broms=cap["modo"], Hu_curta_kN=cap["curta"],
        Hu_longa_kN=cap["longa"], Hu_interm_kN=cap.get("intermediaria", np.nan),
        z_giro_broms_m=cap["z_giro"], z_rotula_broms_m=cap["z_rotula"],
        # resultados p-y (rótulos)
        convergiu=r.convergiu, n_iter=r.n_iter, motivo=r.motivo,
        y_topo_mm=r.y_topo * 1e3, y_topo_D=r.y_topo / D, rot_topo_rad=-r.theta_topo,
        M_topo_kNm=r.M_topo, Mmax_kNm=r.Mmax, z_Mmax_m=r.z_Mmax, z_Mmax_L=r.z_Mmax / L,
        Mmax_fuste_kNm=Mf, z_Mmax_fuste_m=zMf, Vmax_kN=r.Vmax, z_y0_m=r.z_y0,
        Mmax_Mu=r.Mmax / est["Mu"],
        # comprimento crítico
        Lc_m=Lc, L_Lc=L / Lc if np.isfinite(Lc) else np.nan, y_inf_mm=y_inf * 1e3, razao_y_yinf=razao,
        classe_py=("longa" if L >= Lc else "curta") if np.isfinite(Lc) else "",
        tempo_s=time.perf_counter() - t0,
    )
    camadas = [dict(id=id_caso, camada=i, tipo=NOMES_TIPO[c.tipo], topo_m=c.topo, base_m=min(c.base, 999.0),
                    gamma=c.gamma, su0_kPa=c.su0 if c.tipo != AREIA else np.nan,
                    dsu_kPa_m=c.dsu if c.tipo != AREIA else np.nan,
                    eps50=c.eps50 if c.tipo != AREIA else np.nan, phi=c.phi if c.tipo == AREIA else np.nan)
               for i, c in enumerate(solo.camadas)]
    return dict(meta=meta, camadas=camadas, diagramas=diag, solo=solo, resultado=r)
