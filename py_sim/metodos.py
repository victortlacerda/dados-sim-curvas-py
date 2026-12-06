"""Métodos simplificados para estacas sob carga horizontal, com os parâmetros da camada superficial.

Métodos
-------
Broms (1964a, b) .......... carga última Hu (fórmulas fechadas, areia e argila, topo livre e engastado)
Miche (1930) .............. y0 = 2,40·H·T³/EI e Mmáx = 0,79·H·T a 1,32T (topo livre, só H, estaca longa)
nh + Matlock & Reese ...... k = nh·z; solução de Matlock & Reese (1960) para qualquer L/T, topo livre ou
                            engastado, H e M. Os coeficientes Ay, By, Am, Bm são reproduzidos pelo mesmo
                            solver linear em diferenças finitas (teste: 2,435 / 1,623 / 0,772 / 0,93)
Hetényi (1946) ............ k constante (viga finita sobre base elástica), argila rija

Duas versões do módulo de reação
--------------------------------
tab (tabelado, como o projetista faz):
    areia:        nh de Terzaghi (1955) por compacidade (φ < 30° fofa; 30–36° média; > 36° compacta),
                  seca ou submersa (pelo NA): 2,2/6,6/17,6 e 1,3/4,4/10,7 MN/m³
    argila mole:  nh de Davisson (1970) para argila normalmente adensada: 0,35 MN/m³ (su < 12,5 kPa)
                  e 0,70 MN/m³ (su ≥ 12,5 kPa), com su na profundidade representativa
    argila rija:  k de Terzaghi (1955) pela consistência: k_s1 = 27, 54 ou 108 MN/m³ (su 50–100, 100–200,
                  > 200 kPa) e k_h = k_s1·0,305/(1,5·D)  →  Es = k_h·D ≈ 0,2·k_s1
Calibrado pelo módulo E, mesmos parâmetros-base do p-y, em três variantes do módulo:
    cal (E50)  argila: E50 = su(z)/ε50 (metade da tensão desviadora de ruptura 2su sobre ε50), ν = 0,5
               areia:  Hardening Soil com Brinkgreve et al. (2010): RD = (φ − 28)/12,5; E50ref = 60 000·RD kPa;
                       m = 0,7 − RD/3,2; E = Eref·(σ'3/100)^m com σ'3 = (1 − sen φ)·σ'v; ν = 0,3
    ur (Eur)   argila: Eur = 3·E50 (relação usual do Hardening Soil), ν = 0,5
               areia:  Eur,ref = 180 000·RD kPa (= 3·E50ref, Brinkgreve 2010), ν = 0,2
    e0 (E0)    argila: E0 = 3·G0 com G0 = 500·su (pequenas deformações; conferir a relação G0/su), ν = 0,5
               areia:  G0,ref = 60 000 + 68 000·RD kPa (Brinkgreve 2010), E0 = 2·(1 + 0,2)·G0, ν = 0,2
    Es(z) de Vesic (1961): Es = 0,65·(E·D⁴/EI)^(1/12)·E/(1 − ν²)
    nh: ajuste de Es(z) ≈ nh·z por mínimos quadrados em 0–2T (iterado com T); k: média de Es em 0–2R

Profundidade representativa para su e γ' (Broms e tabelas): z_rep = min(L, 10D).
"""
import numpy as np
from scipy.optimize import brentq

from .estaca import ENGASTADO, LIVRE, resolver

GAMMA_W = 9.81
NH_SECA = (2.2e3, 6.6e3, 17.6e3)      # kN/m³
NH_SUB = (1.3e3, 4.4e3, 10.7e3)
VARIANTES_E = {"cal": "E50", "ur": "Eur", "e0": "E0"}       # sufixo da coluna → módulo
VARIANTES = ("tab",) + tuple(VARIANTES_E)
NOME_VARIANTE = {"tab": "tabelado", "cal": "calibrado pelo E50", "ur": "calibrado pelo Eur", "e0": "calibrado pelo E0"}


# ------------------------------------------------------------------ solo da camada superficial
class SoloSimples:
    """Camada superficial homogênea (tipo, γ, NA, su0 + dsu·z, ε50, φ)."""

    def __init__(self, tipo, gamma, na, su0=np.nan, dsu=0.0, eps50=np.nan, phi=np.nan):
        self.tipo, self.gamma, self.na = tipo, gamma, na
        self.su0, self.dsu, self.eps50, self.phi = su0, (0.0 if not np.isfinite(dsu) else dsu), eps50, phi

    def sv(self, z):
        z = np.asarray(z, float)
        return self.gamma * np.minimum(z, self.na) + (self.gamma - GAMMA_W) * np.maximum(z - self.na, 0.0)

    def su(self, z):
        return self.su0 + self.dsu * np.asarray(z, float)

    def E(self, z, modulo="E50"):
        z = np.maximum(np.asarray(z, float), 1e-3)
        if self.tipo == "areia":
            rd = np.clip((self.phi - 28.0) / 12.5, 0.05, 1.0)
            m = 0.7 - rd / 3.2
            s3 = np.maximum((1 - np.sin(np.radians(self.phi))) * self.sv(z), 1.0)
            Eref = {"E50": 60000.0 * rd, "Eur": 180000.0 * rd, "E0": 2.4 * (60000.0 + 68000.0 * rd)}[modulo]
            return Eref * (s3 / 100.0) ** m
        su = self.su(z)
        return {"E50": su / self.eps50, "Eur": 3.0 * su / self.eps50, "E0": 1500.0 * su}[modulo]

    def nu(self, modulo="E50"):
        if self.tipo != "areia":
            return 0.5
        return 0.3 if modulo == "E50" else 0.2


def solo_do_caso(m):
    if m["solo_sup"] == "areia":
        return SoloSimples("areia", m["gamma_sup"], m["NA_m"], phi=m["phi_sup"])
    return SoloSimples(m["solo_sup"], m["gamma_sup"], m["NA_m"], su0=m["su0_sup_kPa"], dsu=m["dsu_sup"],
                       eps50=m["eps50_sup"])


# ------------------------------------------------------------------ módulos de reação
def nh_tabelado(s, D, L):
    z_rep = min(L, 10 * D)
    if s.tipo == "areia":
        i = 0 if s.phi < 30 else (1 if s.phi <= 36 else 2)
        return (NH_SUB if s.na < 0.5 * z_rep else NH_SECA)[i]
    if s.tipo == "argila_mole":
        su = float(np.mean(s.su(np.linspace(0, z_rep, 21))))
        return 350.0 if su < 12.5 else 700.0
    return np.nan


def k_tabelado(s, D, L):
    """Es constante (kN/m²) de Terzaghi para argila rija."""
    if s.tipo != "argila_rija":
        return np.nan
    su = float(np.mean(s.su(np.linspace(0, min(L, 10 * D), 21))))
    ks1 = 27e3 if su < 100 else (54e3 if su < 200 else 108e3)
    return ks1 * 0.305 / (1.5 * D) * D


def _vesic(E, nu, D, EI):
    return 0.65 * (E * D ** 4 / EI) ** (1.0 / 12.0) * E / (1 - nu ** 2)


def nh_calibrado(s, D, EI, T0=2.0, modulo="E50"):
    T = T0
    for _ in range(30):
        z = np.linspace(0.0, 2 * T, 41)[1:]
        Es = _vesic(s.E(z, modulo), s.nu(modulo), D, EI)
        nh = float(np.sum(Es * z) / np.sum(z * z))
        Tn = (EI / nh) ** 0.2
        if abs(Tn - T) < 1e-4 * T:
            break
        T = Tn
    return nh


def k_calibrado(s, D, EI, R0=2.0, modulo="E50"):
    R = R0
    for _ in range(30):
        z = np.linspace(0.0, 2 * R, 41)[1:]
        k = float(np.mean(_vesic(s.E(z, modulo), s.nu(modulo), D, EI)))
        Rn = (EI / k) ** 0.25
        if abs(Rn - R) < 1e-4 * R:
            break
        R = Rn
    return k


# ------------------------------------------------------------------ soluções elásticas
def elastico(L, D, EI, H, M, topo, nh=None, k=None):
    """Solução linear (nh·z ou k constante). Retorna y0, rotação, Mmáx, z(Mmáx), Mmáx no fuste e z."""
    if nh is not None:
        T = (EI / nh) ** 0.2
    else:
        T = (EI / k) ** 0.25
    n = int(np.clip(np.ceil(L / (T / 25.0)), 200, 4000))
    z = np.linspace(0.0, L, n + 1)
    Es = nh * z if nh is not None else np.full(n + 1, k)
    r = resolver(L, D, EI, Es, H, M, topo, n=n)
    Mf, zMf = r.Mmax_fuste()
    return dict(y0=r.y_topo, rot=-r.theta_topo, Mmax=r.Mmax, zMmax=r.z_Mmax, Mf=Mf, zMf=zMf, T=T)


def miche(H, EI, nh):
    T = (EI / nh) ** 0.2
    return dict(y0=2.40 * H * T ** 3 / EI, Mmax=0.79 * H * T, zMmax=1.32 * T, T=T)


# ------------------------------------------------------------------ Broms clássico
def _kp(phi):
    return np.tan(np.radians(45 + phi / 2)) ** 2


def broms_areia(L, D, Mu, gamma, phi, topo=LIVRE, e=0.0):
    """Broms (1964b), areia. gamma: peso específico efetivo representativo."""
    Kp = _kp(phi)
    f = lambda H: 0.82 * np.sqrt(H / (D * Kp * gamma))
    if topo == LIVRE:
        Hs = 0.5 * gamma * D * L ** 3 * Kp / (e + L)
        Hl = brentq(lambda H: H * (e + 0.67 * f(H)) - Mu, 1e-9, 1e9)
        return (Hs, "curta") if Hs <= Hl else (Hl, "longa")
    Hs = 1.5 * gamma * L ** 2 * D * Kp
    if 2.0 / 3.0 * Hs * L <= Mu:
        return Hs, "curta"
    # rótula no topo + giro rígido em torno da ponta: Hu·L = 0,5·γ·D·L³·Kp + Mu  (contínua com a curta)
    Hi = (0.5 * gamma * D * L ** 3 * Kp + Mu) / L
    Hl = brentq(lambda H: H * 0.67 * f(H) - 2 * Mu, 1e-9, 1e9)
    return (Hi, "intermediaria") if Hi <= Hl else (Hl, "longa")


def broms_argila(L, D, Mu, su, topo=LIVRE, e=0.0):
    """Broms (1964a), argila: 9·su·D abaixo de 1,5D."""
    c = 9 * su * D
    Lu = L - 1.5 * D
    if Lu <= 0:
        return 0.0, "curta"
    if topo == LIVRE:
        # curta: Hu(e + 1,5D + 0,5f) = 2,25·D·su·g²,  g = L − 1,5D − f,  Hu = 9·su·D·f
        g_s = lambda f: c * f * (e + 1.5 * D + 0.5 * f) - 2.25 * D * su * (Lu - f) ** 2
        fs = brentq(g_s, 0.0, Lu)
        Hs = c * fs
        # longa: Mu = Hu(e + 1,5D + 0,5f)
        fl = brentq(lambda f: c * f * (e + 1.5 * D + 0.5 * f) - Mu, 0.0, 1e4)
        Hl = c * fl
        return (Hs, "curta") if Hs <= Hl else (Hl, "longa")
    Hs = c * Lu
    if Hs * (0.5 * L + 0.75 * D) <= Mu:
        return Hs, "curta"
    # intermediária (rótula no topo): Mu = 9·su·D·f·(1,5D + 0,5f) − 2,25·su·D·g²  (contínua com a curta)
    gi = lambda f: c * f * (1.5 * D + 0.5 * f) - 2.25 * su * D * (Lu - f) ** 2 - Mu
    Hi = c * brentq(gi, 0.0, Lu)
    fl = brentq(lambda f: c * f * (1.5 * D + 0.5 * f) - 2 * Mu, 0.0, 1e4)
    Hl = c * fl
    return (Hi, "intermediaria") if Hi <= Hl else (Hl, "longa")


def broms(m, s):
    L, D, Mu = m["L_m"], m["D_m"], m["Mu_kNm"]
    topo = LIVRE if m["topo"] == "livre" else ENGASTADO
    z_rep = min(L, 10 * D)
    if s.tipo == "areia":
        g = float(s.sv(z_rep) / z_rep)
        return broms_areia(L, D, Mu, g, s.phi, topo, m["e_m"])
    su = float(np.mean(s.su(np.linspace(0, z_rep, 21))))
    return broms_argila(L, D, Mu, su, topo, m["e_m"])


# ------------------------------------------------------------------ todos os métodos de um caso
def metodos_caso(m):
    s = solo_do_caso(m)
    L, D, EI, H, M = m["L_m"], m["D_m"], m["EI_kNm2"], m["H_kN"], m["M_kNm"]
    topo = LIVRE if m["topo"] == "livre" else ENGASTADO
    out = {"id": m["id"]}
    Hb, modo = broms(m, s)
    out.update(Hu_broms_kN=Hb, modo_broms_classico=modo)

    if s.tipo in ("areia", "argila_mole"):
        rig = {"tab": nh_tabelado(s, D, L), **{v: nh_calibrado(s, D, EI, modulo=mod) for v, mod in VARIANTES_E.items()}}
        for v, nh in rig.items():
            r = elastico(L, D, EI, H, M, topo, nh=nh)
            out[f"nh_{v}_kN_m3"] = nh
            out[f"T_{v}_m"] = r["T"]
            for k in ("y0", "rot", "Mmax", "zMmax", "Mf", "zMf"):
                out[f"{k}_nh_{v}"] = r[k]
            if topo == LIVRE and M == 0:
                mi = miche(H, EI, nh)
                out.update({f"y0_miche_{v}": mi["y0"], f"Mmax_miche_{v}": mi["Mmax"], f"zMmax_miche_{v}": mi["zMmax"]})
    else:
        rig = {"tab": k_tabelado(s, D, L), **{v: k_calibrado(s, D, EI, modulo=mod) for v, mod in VARIANTES_E.items()}}
        for v, k in rig.items():
            r = elastico(L, D, EI, H, M, topo, k=k)
            out[f"k_{v}_kN_m2"] = k
            out[f"T_{v}_m"] = r["T"]
            for kk in ("y0", "rot", "Mmax", "zMmax", "Mf", "zMf"):
                out[f"{kk}_het_{v}"] = r[kk]
    return out
