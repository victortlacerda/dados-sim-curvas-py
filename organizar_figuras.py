"""Copia as figuras geradas pelos scripts para figuras/ com a numeração do artigo."""
import os, shutil

AQUI = os.path.dirname(os.path.abspath(__file__))
MAPA = [
    ('saida/exemplo_caso.png', 'Fig01_exemplo_caso.png'),
    ('saida/figuras/F1_curvas_py.png', 'Fig02_curvas_py.png'),
    ('saida/figuras/F4_curta_longa.png', 'Fig03_curta_longa.png'),
    ('saida/figuras/F5_diagramas_normalizados.png', 'Fig04_diagramas_normalizados.png'),
    ('saida/figuras/F6_surrogate.png', 'Fig05_surrogate.png'),
    ('saida/figuras/G1_y0_nivel_carga.png', 'Fig06_metodos_y0_nivel_carga.png'),
    ('saida/figuras/G7_variantes_modulo.png', 'Fig07_metodos_variantes_modulo.png'),
    ('saida/figuras/F3_distribuicoes.png', 'Fig08_distribuicoes.png'),
    ('saida/figuras/G2_y0_L_T.png', 'Fig09_y0_L_T.png'),
    ('saida/figuras/G3_Mmax.png', 'Fig10_Mmax.png'),
    ('saida/figuras/G4_profundidade_Mmax.png', 'Fig11_profundidade_Mmax.png'),
    ('saida/figuras/G5_Hu_broms.png', 'Fig12_Hu_broms.png'),
    ('saida/figuras/G6_mapa_erro_y0.png', 'Fig13_mapa_erro_y0.png'),
]

for src, nome in MAPA:
    s = os.path.join(AQUI, *src.split('/'))
    if os.path.exists(s):
        shutil.copy2(s, os.path.join(AQUI, 'figuras', nome))
        print('ok ', nome)
    else:
        print('falta', src)
