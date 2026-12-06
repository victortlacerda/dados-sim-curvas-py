"""Curvas p-y (reação do solo por metro de estaca × deslocamento lateral).

Unidades: kN, m, kPa.  p em kN/m, y em m.

Modelos
-------
0  argila mole submersa ............ Matlock (1970), estática e cíclica
1  areia ........................... Reese, Cox & Koop (1974) na forma do API RP 2A (O'Neill & Murchison 1983),
                                     p = A·pu·tanh(k·z·y / (A·pu)), estática (A = 3 − 0,8z/D ≥ 0,9) e cíclica (A = 0,9)
2  argila rija acima do NA ......... Welch & Reese (1972), só estática

Todas as funções trabalham em vetores: um valor por nó da estaca.
"""
import numpy as np

ARGILA_MOLE, AREIA, ARGILA_RIJA = 0, 1, 2
NOMES_SOLO = {ARGILA_MOLE: "argila mole (Matlock)", AREIA: "areia (API)", ARGILA_RIJA: "argila rija (Welch & Reese)"}

LBIN3_KNM3 = 271.447  # 1 lb/in³ em kN/m³

# k do API RP 2A (Fig. 6.8.7-1) × φ. Tabela aproximada, ancorada nos valores de Reese et al. (1974):
# fofa 20/25, média 60/90, compacta 125/225 lb/in³ (submersa / acima do NA).
_PHI_TAB = np.array([25.0, 28.0, 29.0, 30.0, 33.0, 36.0, 38.0, 40.0, 45.0])
_K_SUB = np.array([5.0, 10.0, 20.0, 25.0, 60.0, 100.0, 125.0, 150.0, 200.0])
_K_SEC = np.array([5.0, 12.0, 25.0, 35.0, 90.0, 160.0, 225.0, 300.0, 400.0])


def k_api(phi_graus, submersa):
    """Módulo de reação inicial k (kN/m³) do API em função de φ e da posição em relação ao NA."""
    phi = np.asarray(phi_graus, float)
    ks = np.interp(phi, _PHI_TAB, _K_SUB)
    ka = np.interp(phi, _PHI_TAB, _K_SEC)
    return np.where(submersa, ks, ka) * LBIN3_KNM3


def coef_api(phi_graus):
    """Coeficientes C1, C2, C3 do API (expressões fechadas de Reese et al. 1974)."""
    phi = np.radians(np.asarray(phi_graus, float))
    a = phi / 2.0
    b = np.pi / 4.0 + phi / 2.0
    K0 = 0.4
    Ka = np.tan(np.pi / 4.0 - phi / 2.0) ** 2
    tb, tbf, tf, ta = np.tan(b), np.tan(b - phi), np.tan(phi), np.tan(a)
    C1 = tb ** 2 * ta / tbf + K0 * (tf * np.sin(b) / (np.cos(a) * tbf) + tb * (tf * np.sin(b) - ta))
    C2 = tb / tbf - Ka
    C3 = Ka * (tb ** 8 - 1.0) + K0 * tf * tb ** 4
    return C1, C2, C3


def eps50_tipico(su):
    """ε50 típico em função de su (Matlock 1970; Reese et al. para argilas rijas)."""
    su = np.asarray(su, float)
    return np.select([su < 25, su < 50, su < 100, su < 200], [0.020, 0.010, 0.007, 0.005], 0.004)


class SoloNos:
    """Parâmetros do solo em cada nó da estaca, já com pu, y50 e k calculados.

    tipo, su (kPa), eps50, phi (graus), sv (σ'v, kPa), gam (γ' médio acima, kN/m³), z (m), D (m),
    submersa (bool), ciclica (bool), J (Matlock).
    """

    def __init__(self, z, D, tipo, su, eps50, phi, sv, submersa, ciclica=False, J=0.5):
        self.z = np.asarray(z, float)
        n = self.z.size
        f = lambda v: np.broadcast_to(np.asarray(v, float), (n,)).copy()
        self.D = float(D)
        self.tipo = np.broadcast_to(np.asarray(tipo, int), (n,)).copy()
        self.su, self.eps50, self.phi, self.sv = f(su), f(eps50), f(phi), f(sv)
        self.submersa = np.broadcast_to(np.asarray(submersa, bool), (n,)).copy()
        self.ciclica = bool(ciclica)
        self.J = float(J)
        self._preparar()

    def _preparar(self):
        z, D = self.z, self.D
        argila = self.tipo != AREIA
        su = np.where(argila, np.maximum(self.su, 1e-3), 1.0)
        # --- argilas: pu de Matlock (o mesmo é usado por Welch & Reese) ---
        Np = np.minimum(3.0 + self.sv / su + self.J * z / D, 9.0)
        self.Np = np.where(argila, Np, np.nan)
        self.pu_arg = Np * su * D
        self.y50 = np.where(argila, 2.5 * self.eps50 * D, np.nan)
        # profundidade de transição (Matlock cíclico): z ≥ zr onde Np atinge 9
        self.abaixo_zr = Np >= 9.0 - 1e-9
        Np_raso = 3.0 + self.sv / su + self.J * z / D
        self.razao_zr = np.clip((Np_raso - 3.0) / 6.0, 0.0, 1.0)  # ≈ z/zr para perfil homogêneo
        # --- areia: API ---
        C1, C2, C3 = coef_api(np.where(argila, 30.0, self.phi))
        pus = (C1 * z + C2 * D) * self.sv
        pud = C3 * D * self.sv
        self.pu_are = np.minimum(pus, pud)
        self.k = np.where(argila, 0.0, k_api(self.phi, self.submersa))
        self.A = np.full(z.shape, 0.9) if self.ciclica else np.maximum(3.0 - 0.8 * z / D, 0.9)

    # ------------------------------------------------------------------
    def p(self, y):
        """Reação p (kN/m, com o sinal de y) para o deslocamento y (m) em cada nó."""
        y = np.asarray(y, float)
        ya = np.abs(y)
        out = np.zeros_like(ya)
        # Matlock
        m = self.tipo == ARGILA_MOLE
        if m.any():
            out[m] = _matlock(ya[m], self.pu_arg[m], self.y50[m], self.ciclica, self.abaixo_zr[m], self.razao_zr[m])
        # API
        a = self.tipo == AREIA
        if a.any():
            Apu = self.A[a] * self.pu_are[a]
            with np.errstate(divide="ignore", invalid="ignore"):
                arg = np.where(Apu > 0, self.k[a] * self.z[a] * ya[a] / Apu, 0.0)
            out[a] = Apu * np.tanh(arg)
        # Welch & Reese
        r = self.tipo == ARGILA_RIJA
        if r.any():
            pu, y50 = self.pu_arg[r], self.y50[r]
            out[r] = np.where(ya[r] >= 16 * y50, pu, 0.5 * pu * (ya[r] / y50) ** 0.25)
        return np.sign(y) * out

    def p_limite(self):
        """Reação última de cada nó (o patamar da curva p-y para y muito grande)."""
        return self.p(np.full(self.z.shape, 100.0 * self.D))

    def k_inicial(self, y_ref=None):
        """Módulo secante a um deslocamento pequeno (kN/m²), usado como chute inicial."""
        y_ref = 1e-4 * self.D if y_ref is None else y_ref
        return self.p(np.full(self.z.shape, y_ref)) / y_ref


def _matlock(ya, pu, y50, ciclica, abaixo_zr, razao_zr):
    est = np.where(ya >= 8 * y50, pu, 0.5 * pu * np.cbrt(ya / y50))
    if not ciclica:
        return est
    # cíclica: igual à estática até 3·y50
    p3 = 0.72 * pu
    fundo = np.where(ya <= 3 * y50, est, p3)
    p15 = p3 * razao_zr
    t = np.clip((ya - 3 * y50) / (12 * y50), 0.0, 1.0)
    raso = np.where(ya <= 3 * y50, est, p3 + (p15 - p3) * t)
    return np.where(abaixo_zr, fundo, raso)
