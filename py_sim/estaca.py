"""Estaca como viga sobre molas não lineares (curvas p-y), por diferenças finitas.

Equação (sem carga axial):   EI·y'''' + Es(y)·y = 0,   com z para baixo a partir do nível do terreno.

Convenção de sinais (conferida contra Hetényi nos testes):
    H > 0 empurra o topo no sentido +y;  M > 0 tem o mesmo sentido de uma força H aplicada acima do terreno
    (M = H·e);  M(z) = EI·y'' e V(z) = EI·y''', de modo que M(0) = M aplicado e V(0) = H.

Contorno no topo:  livre       → EI·y'' = M   e  EI·y''' = H
                   engastado   → y' = 0       e  EI·y''' = H    (o momento no topo vira resultado)
Contorno na ponta: livre       → y'' = 0      e  y''' = 0

Malha: n trechos iguais (n + 1 nós) mais dois nós fictícios em cada extremidade; sistema de banda 4+4.
Não linearidade: iteração com o módulo secante Es = p(y)/y em cada nó (método usual do COM624/LPILE).
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

LIVRE, ENGASTADO = 0, 1


@dataclass
class Resultado:
    z: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    M: np.ndarray
    V: np.ndarray
    p: np.ndarray
    Es: np.ndarray
    convergiu: bool
    n_iter: int
    motivo: str = ""

    # --- grandezas de resumo ---
    @property
    def y_topo(self):
        return float(self.y[0])

    @property
    def theta_topo(self):
        return float(self.theta[0])

    @property
    def M_topo(self):
        return float(self.M[0])

    @property
    def i_Mmax(self):
        return int(np.argmax(np.abs(self.M)))

    @property
    def Mmax(self):
        return float(np.abs(self.M[self.i_Mmax]))

    @property
    def z_Mmax(self):
        return float(self.z[self.i_Mmax])

    def Mmax_fuste(self):
        """Maior |M| no fuste: depois da primeira troca de sinal do momento quando o topo tem momento
        (engastado ou M aplicado ≠ 0 de sinal oposto); senão, o maior |M| abaixo do topo."""
        s = np.sign(self.M)
        i0 = 1
        if abs(self.M[0]) > 1e-9 * max(np.max(np.abs(self.M)), 1e-12):
            tr = np.nonzero(s[1:] * s[0] < 0)[0]
            if tr.size and np.max(np.abs(self.M[tr[0] + 1:])) > 0:
                # só considera o pico de sinal oposto se o máximo absoluto não estiver no topo
                if np.argmax(np.abs(self.M)) == 0:
                    i0 = tr[0] + 1
        k = np.argmax(np.abs(self.M[i0:])) + i0
        return float(abs(self.M[k])), float(self.z[k])

    @property
    def Vmax(self):
        return float(np.max(np.abs(self.V)))

    @property
    def z_y0(self):
        """Primeira profundidade de deslocamento nulo (ponto de giro aparente)."""
        s = np.sign(self.y)
        k = np.nonzero(s[1:] * s[:-1] < 0)[0]
        if k.size == 0:
            return float("nan")
        i = k[0]
        return float(self.z[i] - self.y[i] * (self.z[i + 1] - self.z[i]) / (self.y[i + 1] - self.y[i]))


class _MediaTributaria:
    """Média da reação do solo no trecho de influência de cada nó (m subpontos).

    Evita que o resultado "pule" quando uma interface de camada atravessa um nó ao mudar L ou a malha.
    """

    def __init__(self, solo_fn, z, m=5):
        h = z[1] - z[0]
        off = (np.arange(m) + 0.5) / m - 0.5
        zs = np.clip(z[:, None] + h * off[None, :], 0.0, z[-1])
        self.m = m
        self.nos = solo_fn(zs.ravel())

    def p(self, y):
        return self.nos.p(np.repeat(np.asarray(y, float), self.m)).reshape(-1, self.m).mean(axis=1)

    def p_limite(self):
        return self.nos.p_limite().reshape(-1, self.m).mean(axis=1)

    def k_inicial(self, y_ref=None):
        return self.nos.k_inicial(y_ref).reshape(-1, self.m).mean(axis=1)


def _malha(L, D, EI, solo_fn):
    """Número de trechos: h ≤ L/100, h ≤ D/2 e h ≤ R/25, com R = (EI/Es)^¼ estimado a 1% de D."""
    zt = np.linspace(0.0, min(L, 10.0 * D), 21)
    nos = solo_fn(zt)
    Es = np.max(nos.p(np.full(zt.shape, 0.01 * D)) / (0.01 * D))
    h = min(L / 100.0, 0.5 * D)
    if Es > 0:
        h = min(h, (EI / Es) ** 0.25 / 25.0)
    return int(np.clip(np.ceil(L / h), 100, 3000))


def _matriz_base(n, h, EI, topo):
    """Matriz de banda (l = u = 4) sem as molas. Incógnitas: y_-2 … y_n+2 (n + 5)."""
    N = n + 5
    lu = 4
    ab = np.zeros((2 * lu + 1, N))

    def put(i, j, v):
        ab[lu + i - j, j] += v

    # linha 0: cortante no topo, EI·y''' = H   (2h³ no denominador)
    c = EI / (2 * h ** 3)
    for j, v in zip(range(0, 5), (-1.0, 2.0, 0.0, -2.0, 1.0)):
        put(0, j, c * v)
    # linha 1: momento (livre) ou rotação nula (engastado)
    if topo == LIVRE:
        c = EI / h ** 2
        for j, v in zip(range(1, 4), (1.0, -2.0, 1.0)):
            put(1, j, c * v)
    else:
        put(1, 1, -1.0)
        put(1, 3, 1.0)
    # nós 0 … n
    c = EI / h ** 4
    for i in range(n + 1):
        r = i + 2
        for k, v in enumerate((1.0, -4.0, 6.0, -4.0, 1.0)):
            put(r, i + k, c * v)
    # ponta: y'' = 0 e y''' = 0
    put(n + 3, n + 1, 1.0)
    put(n + 3, n + 2, -2.0)
    put(n + 3, n + 3, 1.0)
    for j, v in zip(range(n, n + 5), (-1.0, 2.0, 0.0, -2.0, 1.0)):
        put(n + 4, j, v)
    return ab


def resolver(L, D, EI, solo, H, M=0.0, topo=LIVRE, n=None, tol=1e-6, max_iter=400, y_ruptura=None):
    """Resolve a estaca.

    solo: função z (array) → objeto com método p(y) (SoloNos) ou o próprio SoloNos já montado nos nós;
          também aceita um número ou array (módulo de reação Es constante em kN/m², caso linear).
    n: número de trechos (padrão: ver _malha).
    """
    linear = np.isscalar(solo) or isinstance(solo, np.ndarray)
    if n is None:
        n = 200 if linear else _malha(L, D, EI, solo if callable(solo) else (lambda zz: solo))
    h = L / n
    z = np.linspace(0.0, L, n + 1)
    y_ruptura = 3.0 * D if y_ruptura is None else y_ruptura

    if linear:
        Es = np.broadcast_to(np.asarray(solo, float), (n + 1,)).copy()
        nos = None
    else:
        nos = _MediaTributaria(solo, z) if callable(solo) else solo
        Es = nos.k_inicial()

    ab0 = _matriz_base(n, h, EI, topo)
    b = np.zeros(n + 5)
    b[0] = H
    b[1] = M if topo == LIVRE else 0.0
    idx = np.arange(2, n + 3)
    y_piso = 1e-6 * max(D, 0.1)

    u = None
    ok, motivo, it = False, "", 0
    for it in range(1, max_iter + 1):
        ab = ab0.copy()
        ab[4, idx] += Es
        u_novo = solve_banded((4, 4), ab, b)
        yn = u_novo[2:n + 3]
        if not np.all(np.isfinite(yn)) or np.max(np.abs(yn)) > y_ruptura:
            u, motivo = u_novo, "deslocamento acima do limite (sem equilíbrio: ruptura do solo)"
            break
        if linear:
            u, ok = u_novo, True
            break
        if u is not None:
            dy = np.max(np.abs(u_novo - u)[2:n + 3])
            if dy <= tol * max(np.max(np.abs(yn)), 1e-9):
                u, ok = u_novo, True
                break
        u = u_novo
        ya = np.maximum(np.abs(yn), y_piso)
        Es_novo = nos.p(ya) / ya
        # amortecimento leve só se houver oscilação (raro)
        Es = Es_novo if it < 50 else 0.5 * (Es + Es_novo)
    else:
        motivo = "não convergiu no número máximo de iterações"

    y = u[2:n + 3]
    theta = (u[3:n + 4] - u[1:n + 2]) / (2 * h)
    Mz = EI * (u[3:n + 4] - 2 * u[2:n + 3] + u[1:n + 2]) / h ** 2
    Vz = EI * (u[4:n + 5] - 2 * u[3:n + 4] + 2 * u[1:n + 2] - u[0:n + 1]) / (2 * h ** 3)
    p = Es * y if linear else (nos.p(y) if ok else Es * y)
    return Resultado(z, y, theta, Mz, Vz, p, Es, ok, it, motivo)
