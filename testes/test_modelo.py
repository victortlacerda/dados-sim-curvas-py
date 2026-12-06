"""Verificações do solver p-y contra soluções fechadas e de consistência física."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from py_sim.capacidade import capacidade_broms, comprimento_critico, perfil_p_lim  # noqa: E402
from py_sim.caso import gerar_caso  # noqa: E402
from py_sim.curvas_py import AREIA, ARGILA_MOLE, ARGILA_RIJA, SoloNos, coef_api  # noqa: E402
from py_sim.estaca import ENGASTADO, LIVRE, resolver  # noqa: E402
from py_sim.solo import Camada, PerfilSolo  # noqa: E402

EI, K, H, M = 2.0e5, 2.0e4, 100.0, 50.0
BETA = (K / (4 * EI)) ** 0.25


# 1–2. Hetényi: viga semi-infinita sobre molas lineares (k constante)
def test_hetenyi_topo_livre():
    r = resolver(40.0, 0.6, EI, K, H, M, LIVRE, n=1000)
    assert r.y_topo == pytest.approx(2 * H * BETA / K + 2 * M * BETA ** 2 / K, rel=2e-3)
    assert -r.theta_topo == pytest.approx(2 * H * BETA ** 2 / K + 4 * M * BETA ** 3 / K, rel=2e-3)
    assert r.M_topo == pytest.approx(M, rel=1e-6) and r.V[0] == pytest.approx(H, rel=1e-6)


def test_hetenyi_topo_engastado():
    r = resolver(40.0, 0.6, EI, K, H, 0.0, ENGASTADO, n=1000)
    assert r.y_topo == pytest.approx(H * BETA / K, rel=2e-3)
    assert r.M_topo == pytest.approx(-H / (2 * BETA), rel=2e-3)
    assert abs(r.theta_topo) < 1e-12


# 3. Matlock & Reese (1960): k = nh·z, estaca longa
def test_matlock_reese_nh():
    nh, D = 5000.0, 0.6
    T = (EI / nh) ** 0.2
    n = 2000
    z = np.linspace(0, 12 * T, n + 1)
    r = resolver(12 * T, D, EI, nh * z, H, 0.0, LIVRE, n=n)
    assert r.y_topo == pytest.approx(2.435 * H * T ** 3 / EI, rel=1e-2)
    assert r.Mmax == pytest.approx(0.772 * H * T, rel=1e-2)
    assert r.z_Mmax == pytest.approx(1.32 * T, rel=5e-2)
    r = resolver(12 * T, D, EI, nh * z, H, 0.0, ENGASTADO, n=n)
    assert r.y_topo == pytest.approx(0.93 * H * T ** 3 / EI, rel=1e-2)
    assert r.M_topo == pytest.approx(-0.93 * H * T, rel=1e-2)


# 4. Equilíbrio global: ∑p = H e ∑p·z = M no topo livre
def test_equilibrio_nao_linear():
    p = PerfilSolo([Camada(ARGILA_MOLE, 0, 50, 16, su0=8, dsu=1.5, eps50=0.02)], na=0.5)
    r = resolver(15.0, 0.5, 1e5, p.funcao(0.5), 60.0, 40.0, LIVRE)
    assert r.convergiu
    assert np.trapezoid(r.p, r.z) == pytest.approx(60.0, rel=1e-2)
    assert -np.trapezoid(r.p * r.z, r.z) == pytest.approx(40.0, rel=2e-2)


# 5. Convergência de malha
def test_convergencia_malha():
    p = PerfilSolo([Camada(AREIA, 0, 50, 19, phi=33)], na=1.0)
    fn = p.funcao(0.6)
    r1 = resolver(12.0, 0.6, 3e5, fn, 200.0, 0, LIVRE, n=200)
    r2 = resolver(12.0, 0.6, 3e5, fn, 200.0, 0, LIVRE, n=800)
    assert r1.y_topo == pytest.approx(r2.y_topo, rel=1e-2)
    assert r1.Mmax == pytest.approx(r2.Mmax, rel=1e-2)


# 6. Curvas p-y: patamares e continuidade
def test_curvas_py():
    z = np.array([2.0])
    mat = SoloNos(z, 0.5, ARGILA_MOLE, 20.0, 0.02, 30, 15.0, True)
    y50 = 2.5 * 0.02 * 0.5
    assert mat.p(np.array([8 * y50]))[0] == pytest.approx(mat.pu_arg[0], rel=1e-9)
    assert mat.p(np.array([y50]))[0] == pytest.approx(0.5 * mat.pu_arg[0])
    cic = SoloNos(z, 0.5, ARGILA_MOLE, 20.0, 0.02, 30, 15.0, True, ciclica=True)
    assert cic.p(np.array([3 * y50]))[0] == pytest.approx(mat.p(np.array([3 * y50]))[0])
    assert cic.p(np.array([50 * y50]))[0] < 0.73 * mat.pu_arg[0]
    wr = SoloNos(z, 0.5, ARGILA_RIJA, 150.0, 0.005, 30, 30.0, False)
    y50r = 2.5 * 0.005 * 0.5
    assert wr.p(np.array([16 * y50r]))[0] == pytest.approx(wr.pu_arg[0], rel=1e-9)
    are = SoloNos(z, 0.5, AREIA, 0, 0, 35.0, 18.0, True)
    yy = 1e-7
    assert are.p(np.array([yy]))[0] / yy == pytest.approx(are.k[0] * 2.0, rel=1e-3)
    assert are.p(np.array([-0.01]))[0] == -are.p(np.array([0.01]))[0]


def test_coef_api_phi30():
    C1, C2, C3 = coef_api(30.0)
    assert C1 == pytest.approx(1.91, abs=0.03) and C2 == pytest.approx(2.67, abs=0.03)
    assert C3 == pytest.approx(28.7, abs=0.5)


# 7. Broms generalizado: soluções fechadas para p constante e p ∝ z
def test_broms_fechado():
    z = np.linspace(0, 10, 4001)
    assert capacidade_broms(z, np.full_like(z, 50.0), 1e9)["Hu"] == pytest.approx(0.4142 * 500, rel=1e-3)
    assert capacidade_broms(z, 3 * z, 1e9)["Hu"] == pytest.approx(0.12996 * 300, rel=1e-3)
    assert capacidade_broms(z, np.full_like(z, 50.0), 1e9, ENGASTADO)["Hu"] == pytest.approx(500, rel=1e-6)
    c = capacidade_broms(z, np.full_like(z, 50.0), 400.0)
    assert c["modo"] == "longa" and c["Hu"] == pytest.approx(200.0, rel=1e-3)
    c = capacidade_broms(z, np.full_like(z, 50.0), 400.0, ENGASTADO)
    # intermediário (rótula no topo + giro rígido) governa: 100·√58 − 500 < duas rótulas 50·√32
    assert c["modo"] == "intermediaria" and c["Hu"] == pytest.approx(100 * np.sqrt(58) - 500, rel=1e-3)
    assert c["longa"] == pytest.approx(50 * np.sqrt(32), rel=1e-3)


# 8. p-y e Broms usam o mesmo p_lim: estaca curta converge abaixo de Hu e rompe acima
def test_capacidade_coerente_com_py():
    p = PerfilSolo([Camada(ARGILA_MOLE, 0, 50, 16, su0=10, dsu=1.5, eps50=0.02)], na=0.0)
    D, L, EIr = 0.6, 3.0, 5e6
    fn = p.funcao(D)
    zc, pl = perfil_p_lim(fn, L)
    Hu = capacidade_broms(zc, pl, 1e9)["Hu"]
    assert resolver(L, D, EIr, fn, 0.9 * Hu, 0, LIVRE).convergiu
    assert not resolver(L, D, EIr, fn, 1.1 * Hu, 0, LIVRE).convergiu


# 9. Comprimento crítico: estaca longa não muda com L; curta sim
def test_comprimento_critico():
    p = PerfilSolo([Camada(AREIA, 0, 80, 19, phi=33)], na=1.0)
    fn = p.funcao(0.5)
    Lc, y_inf, razao = comprimento_critico(15.0, 0.5, 1.5e5, fn, 80.0, 0.0, LIVRE)
    assert 2.0 < Lc < 15.0 and razao == pytest.approx(1.0, abs=0.01)
    assert resolver(Lc, 0.5, 1.5e5, fn, 80.0, 0, LIVRE).y_topo <= 1.05 * y_inf * 1.001


# 10. Banco reprodutível e rótulos coerentes
def test_reprodutivel_e_rotulos():
    a, b = gerar_caso(7, 11)["meta"], gerar_caso(7, 11)["meta"]
    assert a["y_topo_mm"] == b["y_topo_mm"] and a["L_m"] == b["L_m"]
    for i in range(30):
        m = gerar_caso(2026, i)["meta"]
        assert m["convergiu"] and m["y_topo_mm"] > 0 and m["Mmax_kNm"] > 0
        assert 0 <= m["z_Mmax_m"] <= m["L_m"]
        assert m["H_kN"] < m["Hu_kN"]
        if m["topo"] == "engastado":
            assert abs(m["rot_topo_rad"]) < 1e-9 and m["M_kNm"] == 0
        assert m["classe_py"] == ("longa" if m["L_m"] >= m["Lc_m"] else "curta")


# ------------------------------------------------------------------ métodos simplificados
from py_sim.metodos import (SoloSimples, broms_areia, broms_argila, elastico, k_calibrado,  # noqa: E402
                            miche, nh_calibrado, nh_tabelado)


# 11. Broms clássico: fórmulas de livro e continuidade curta → intermediária no engastado
def test_broms_classico():
    Kp = np.tan(np.radians(60)) ** 2
    H, modo = broms_areia(5.0, 0.5, 1e9, 10.0, 30.0, LIVRE, e=1.0)
    assert modo == "curta" and H == pytest.approx(0.5 * 10 * 0.5 * 125 * Kp / 6.0)
    H, modo = broms_areia(5.0, 0.5, 1e9, 10.0, 30.0, ENGASTADO)
    assert modo == "curta" and H == pytest.approx(1.5 * 10 * 25 * 0.5 * Kp)
    Mlim = 10 * 0.5 * 125 * Kp                      # (2/3)·Hs·L: fronteira curta/intermediária
    Hi, modo = broms_areia(5.0, 0.5, 0.999 * Mlim, 10.0, 30.0, ENGASTADO)
    assert modo == "intermediaria" and Hi == pytest.approx(1.5 * 10 * 25 * 0.5 * Kp, rel=2e-3)
    # argila, topo livre, longa: Mu = Hu(e + 1,5D + 0,5f), f = Hu/(9suD)
    H, modo = broms_argila(20.0, 0.5, 100.0, 40.0, LIVRE, e=0.0)
    f = H / (9 * 40 * 0.5)
    assert modo == "longa" and H * (0.75 + 0.5 * f) == pytest.approx(100.0, rel=1e-6)
    Hs = 9 * 40 * 0.5 * (4.0 - 0.75)
    Mlim = Hs * (0.5 * 4.0 + 0.75 * 0.5)
    Hi, modo = broms_argila(4.0, 0.5, 0.999 * Mlim, 40.0, ENGASTADO)
    assert modo == "intermediaria" and Hi == pytest.approx(Hs, rel=2e-3)


# 12. Miche × Matlock & Reese (estaca longa, só H) e Hetényi semi-infinito
def test_elasticos():
    EIx, nh = 2e5, 5000.0
    T = (EIx / nh) ** 0.2
    r = elastico(12 * T, 0.6, EIx, 100.0, 0.0, LIVRE, nh=nh)
    assert r["y0"] == pytest.approx(miche(100.0, EIx, nh)["y0"], rel=2e-2)
    assert r["Mmax"] == pytest.approx(miche(100.0, EIx, nh)["Mmax"], rel=3e-2)
    r = elastico(40.0, 0.6, EI, 100.0, 0.0, LIVRE, k=K)
    assert r["y0"] == pytest.approx(2 * 100 * BETA / K, rel=2e-3)


# 13. Módulos de reação: valores tabelados e calibrados positivos e na ordem esperada
def test_modulos_reacao():
    fofa, compacta = SoloSimples("areia", 18, 10, phi=29), SoloSimples("areia", 18, 0, phi=38)
    assert nh_tabelado(fofa, 0.5, 10) == 2.2e3 and nh_tabelado(compacta, 0.5, 10) == 10.7e3
    assert 0 < nh_calibrado(fofa, 0.5, 1e5) < nh_calibrado(SoloSimples("areia", 18, 10, phi=38), 0.5, 1e5)
    rija = SoloSimples("argila_rija", 20, 5, su0=150, eps50=0.005)
    assert k_calibrado(rija, 0.5, 1e5) > 0


# 14. Variantes do módulo: E0 > Eur > E50 → nh e k calibrados na mesma ordem
def test_variantes_modulo():
    for s in (SoloSimples("areia", 18, 2, phi=33), SoloSimples("argila_mole", 15, 0, su0=10, dsu=1.5, eps50=0.02)):
        n50, nur, n0 = (nh_calibrado(s, 0.5, 1e5, modulo=m) for m in ("E50", "Eur", "E0"))
        assert 0 < n50 < nur < n0
    rija = SoloSimples("argila_rija", 20, 5, su0=150, eps50=0.005)
    k50, kur, k0 = (k_calibrado(rija, 0.5, 1e5, modulo=m) for m in ("E50", "Eur", "E0"))
    assert 0 < k50 < kur < k0
