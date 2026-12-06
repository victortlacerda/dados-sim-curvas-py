"""Perfil de solo em camadas → parâmetros p-y em cada nó da estaca."""
from dataclasses import dataclass, field

import numpy as np

from .curvas_py import AREIA, SoloNos

GAMMA_W = 9.81


@dataclass
class Camada:
    tipo: int            # ARGILA_MOLE, AREIA ou ARGILA_RIJA
    topo: float          # m
    base: float          # m
    gamma: float         # peso específico natural (kN/m³); abaixo do NA usa γ − γw
    su0: float = 0.0     # su no topo da camada (kPa)
    dsu: float = 0.0     # crescimento de su com a profundidade dentro da camada (kPa/m)
    eps50: float = 0.01
    phi: float = 30.0    # graus (areia)


@dataclass
class PerfilSolo:
    camadas: list
    na: float = 0.0      # profundidade do nível d'água (m)
    J: float = 0.5
    _cache: dict = field(default_factory=dict, repr=False)

    def camada_em(self, z):
        z = np.asarray(z, float)
        topos = np.array([c.topo for c in self.camadas])
        i = np.searchsorted(topos, z, side="right") - 1
        return np.clip(i, 0, len(self.camadas) - 1)

    def sigma_v_ef(self, z):
        """σ'v (kPa) integrando γ' em grade fina."""
        zmax = max(float(np.max(z)), self.camadas[-1].base)
        zg = np.linspace(0.0, zmax, 4001)
        ic = self.camada_em(zg)
        gam = np.array([c.gamma for c in self.camadas])[ic]
        gef = np.where(zg > self.na, gam - GAMMA_W, gam)
        sv = np.concatenate([[0.0], np.cumsum(0.5 * (gef[1:] + gef[:-1]) * np.diff(zg))])
        return np.interp(z, zg, sv)

    def nos(self, z, D, ciclica=False):
        z = np.asarray(z, float)
        ic = self.camada_em(z)
        cs = self.camadas
        tipo = np.array([c.tipo for c in cs])[ic]
        su = np.array([c.su0 for c in cs])[ic] + np.array([c.dsu for c in cs])[ic] * (z - np.array([c.topo for c in cs])[ic])
        eps = np.array([c.eps50 for c in cs])[ic]
        phi = np.array([c.phi for c in cs])[ic]
        sv = self.sigma_v_ef(z)
        return SoloNos(z, D, tipo, su, eps, phi, sv, submersa=z > self.na, ciclica=ciclica, J=self.J)

    def funcao(self, D, ciclica=False):
        """Função z → SoloNos, para passar ao resolver()."""
        return lambda z: self.nos(z, D, ciclica)

    def descricao(self):
        nomes = {0: "argila mole", 1: "areia", 2: "argila rija"}
        partes = []
        fmt = lambda c: f"{c.topo:.1f}–{c.base:.1f} m" if c.base < 999 else f"abaixo de {c.topo:.1f} m"
        for c in self.camadas:
            if c.tipo == AREIA:
                partes.append(f"{nomes[c.tipo]} φ={c.phi:.0f}° ({fmt(c)})")
            else:
                partes.append(f"{nomes[c.tipo]} su={c.su0:.0f}+{c.dsu:.1f}·Δz kPa ({fmt(c)})")
        return "; ".join(partes) + f"; NA={self.na:.1f} m"
