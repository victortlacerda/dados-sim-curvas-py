"""Capacidade lateral última (Broms generalizado) e comprimento crítico pelo p-y.

Broms generalizado
------------------
Usa o mesmo perfil de reação última p_lim(z) das curvas p-y (o patamar de cada curva), no lugar das
distribuições simplificadas de Broms (9·su·D a partir de 1,5D; 3·Kp·γ·D·z). Cada mecanismo é cinematicamente
admissível; a carga de colapso é o menor valor entre eles.

Com P(z) = ∫0^z p dz e A(z) = ∫0^z p·z dz:

Topo livre (M = H·e)
  rígida (curta):   giro em z_r,   H = 2P(z_r) − P(L),   H·e + 2A(z_r) − A(L) = 0
  rótula (longa):   cortante nula em f,   H = P(f),   M(f) = H·e + A(f) = Mu
Topo engastado (momento de engaste ≤ Mu)
  translação (curta):        H = P(L)              (exige A(L) ≤ Mu)
  intermediária:             rótula no topo e giro rígido abaixo:  −Mu + 2A(z_r) − A(L) = 0,  H = 2P(z_r) − P(L)
  duas rótulas (longa):      H = P(f),  A(f) = 2·Mu

Comprimento crítico (Lc)
------------------------
Menor L em que o deslocamento no topo fica a no máximo `tol` (padrão 5%) acima do da estaca "infinita",
mantidos D, EI, solo, H, M e o topo. Estaca curta: L < Lc; longa: L ≥ Lc.
"""
import numpy as np

from .estaca import LIVRE, resolver


def perfil_p_lim(solo_fn, L, n=2000):
    z = np.linspace(0.0, L, n + 1)
    pl = solo_fn(z).p_limite()
    return z, pl


def _cumul(z, pl):
    dz = np.diff(z)
    P = np.concatenate([[0.0], np.cumsum(0.5 * (pl[1:] + pl[:-1]) * dz)])
    q = pl * z
    A = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * dz)])
    return P, A


def _raiz(zg, g):
    """Primeira raiz de g (amostrada em zg) por interpolação linear; None se não houver troca de sinal."""
    s = np.nonzero(np.diff(np.sign(g)) != 0)[0]
    if s.size == 0:
        return None
    i = s[0]
    return zg[i] - g[i] * (zg[i + 1] - zg[i]) / (g[i + 1] - g[i])


def capacidade_broms(z, pl, Mu, topo=LIVRE, e=0.0):
    """Retorna dict com Hu de cada mecanismo, o Hu governante e o modo ('curta', 'intermediaria', 'longa')."""
    P, A = _cumul(z, pl)
    PL, AL = P[-1], A[-1]
    out = {}
    if topo == LIVRE:
        g = e * (2 * P - PL) + 2 * A - AL
        zr = _raiz(z, g)
        out["curta"] = float(np.interp(zr, z, 2 * P - PL)) if zr is not None else np.inf
        out["z_giro"] = zr if zr is not None else np.nan
        f = _raiz(z, P * e + A - Mu)
        out["longa"] = float(np.interp(f, z, P)) if f is not None else np.inf
        out["z_rotula"] = f if f is not None else np.nan
    else:
        out["curta"] = PL if AL <= Mu else np.inf
        g = -Mu + 2 * A - AL
        zr = _raiz(z, g) if Mu < AL else None
        out["intermediaria"] = float(np.interp(zr, z, 2 * P - PL)) if zr is not None else np.inf
        out["z_giro"] = zr if zr is not None else np.nan
        f = _raiz(z, A - 2 * Mu)
        out["longa"] = float(np.interp(f, z, P)) if f is not None else np.inf
        out["z_rotula"] = f if f is not None else np.nan
    modos = [k for k in ("curta", "intermediaria", "longa") if k in out]
    m = min(modos, key=lambda k: out[k])
    out["Hu"], out["modo"] = out[m], m
    return out


def comprimento_critico(L, D, EI, solo_fn, H, M, topo, tol=0.05, ciclos=14):
    """Lc numérico pelo p-y. Retorna (Lc, y_inf, y(L)/y_inf)."""
    def ytopo(Lx):
        r = resolver(Lx, D, EI, solo_fn, H, M, topo)
        return r.y_topo if r.convergiu else np.inf

    # estaca "infinita": aumenta até o y no topo estabilizar
    L_inf = max(2.0 * L, 30.0 * D)
    y_inf = ytopo(L_inf)
    for _ in range(6):
        y2 = ytopo(1.5 * L_inf)
        if np.isfinite(y_inf) and abs(y2 - y_inf) <= 1e-3 * abs(y2):
            break
        L_inf, y_inf = 1.5 * L_inf, y2
    if not np.isfinite(y_inf) or y_inf <= 0:
        return np.nan, np.nan, np.nan
    alvo = (1.0 + tol) * y_inf
    yL = ytopo(L)
    razao = yL / y_inf if np.isfinite(yL) else np.inf
    # bisseção em log(L) entre um comprimento curto (que falha ou passa do alvo) e L_inf
    lo, hi = max(2.0 * D, 0.5), L_inf
    if ytopo(lo) <= alvo:
        return lo, y_inf, razao
    for _ in range(ciclos):
        mid = np.sqrt(lo * hi)
        if ytopo(mid) <= alvo:
            hi = mid
        else:
            lo = mid
        if hi / lo < 1.01:
            break
    return hi, y_inf, razao
