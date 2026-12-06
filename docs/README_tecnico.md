> Manual técnico original do repositório (antes era o README da raiz). O README da raiz agora traz a introdução e o rascunho do artigo.

# dados-sim-curvas-py — estacas sob carga horizontal por curvas p-y, em lote

Banco **rotulado** de estacas carregadas lateralmente. Cada caso é uma **viga sobre molas não lineares**
resolvida por **diferenças finitas** (o mesmo modelo do COM624/LPILE), com curvas p-y de:

| solo | modelo | carga |
|---|---|---|
| argila mole | Matlock (1970) | estática e cíclica |
| areia | Reese, Cox & Koop (1974) na forma do API RP 2A (O'Neill & Murchison 1983) | estática e cíclica |
| argila rija acima do NA | Welch & Reese (1972) | só estática |

O lote varia **L, D, EI, solo (1 a 3 camadas), H, M (excentricidade e) e o topo (livre ou engastado)**. Saem,
para cada caso: **deslocamento e rotação no topo, Mmáx e a profundidade onde ele ocorre**, cortante máxima,
ponto de deslocamento nulo e a **classificação curta × longa** por dois critérios independentes
(comprimento crítico pelo p-y e mecanismo de Broms generalizado).

---

## Como usar (Windows)

| arquivo | o que faz |
|---|---|
| `0_instalar.bat` | instala numpy, scipy, pandas, matplotlib, scikit-learn, tabulate e pytest |
| `1_exemplo_um_caso.bat` | resolve **um** caso, imprime o resumo e abre `saida/exemplo_caso.png` (+ CSV com y, θ, M, V, p e Es) |
| `2_gerar_banco.bat` | gera o banco (padrão: 5000 casos) em todos os núcleos |
| `3_analisar.bat` | figuras F1–F6 em `saida/figuras/` e tabelas em `saida/resumo.md` |
| `4_testes.bat` | verificações contra soluções fechadas e de consistência |
| `6_metodos_simplificados.bat` | Broms, Miche, nh + Matlock & Reese e Hetényi em todos os casos do banco; figuras G1–G6 e `saida/resumo_metodos.md` |
| `5_atualizar_github.bat` | envia a pasta para o GitHub (repositório `victortlacerda/dados-sim-curvas-py`) |
| `RODAR_TUDO.bat` | testes → exemplo → banco → análises → métodos simplificados |

Linha de comando: `python gerar_banco.py --n 5000 --semente 2026`, `python exemplo.py --id 16`,
`python analisar.py`.

Velocidade: ~20 casos/s por núcleo, já incluindo a busca do comprimento crítico (10–20 soluções extras por caso).
5000 casos levam de 2 a 4 min num PC de 4 núcleos.

---

## O modelo

### 1. Equação e contorno

```
EI·y'''' + Es(y)·y = 0          z para baixo a partir do terreno; Es = p(y)/y (módulo secante)
M(z) = EI·y''      V(z) = EI·y'''

topo livre:      EI·y'' = M   e  EI·y''' = H        (M = H·e, mesmo sentido de H aplicado acima do terreno)
topo engastado:  y' = 0       e  EI·y''' = H        (o momento de engaste é resultado)
ponta:           y'' = 0      e  y''' = 0
```

- Diferenças finitas centrais com dois nós fictícios em cada ponta; sistema de banda 4+4 (`scipy.linalg.solve_banded`).
- Malha: h ≤ L/100, h ≤ D/2 e h ≤ R/25, com R = (EI/Es)^¼ estimado a y = 1% de D (de 100 a 3000 trechos).
- **Média tributária**: a reação de cada nó é a média de 5 subpontos no seu trecho de influência. Sem isso,
  o resultado "pula" quando uma interface de camada atravessa um nó ao variar L (chegava a ±10% em y no topo).
- Iteração secante até a variação de y ser < 10⁻⁶ do máximo. Se y passa de 3D, o caso é marcado como
  **ruptura** (o solo não equilibra a carga).

### 2. Curvas p-y

**Matlock (argila mole)**
```
pu = min(3 + σ'v/su + J·z/D ; 9)·su·D        J = 0,5
y50 = 2,5·ε50·D        p = 0,5·pu·(y/y50)^(1/3)  até 8·y50, depois pu
cíclica: igual até 3·y50; abaixo de zr fica em 0,72pu; acima de zr cai até 0,72pu·z/zr em 15·y50
```

**API (areia)**
```
pu = min[(C1·z + C2·D)·σ'v ; C3·D·σ'v]        C1, C2, C3 pelas expressões fechadas de Reese et al. (1974)
p = A·pu·tanh(k·z·y / (A·pu))       A = 3 − 0,8z/D ≥ 0,9 (estática) ; A = 0,9 (cíclica)
k(φ, acima/abaixo do NA): tabela aproximada da Fig. 6.8.7-1 do API
```

**Welch & Reese (argila rija acima do NA)**
```
pu como Matlock     y50 = 2,5·ε50·D     p = 0,5·pu·(y/y50)^0,25  até 16·y50, depois pu
```

### 3. Broms generalizado (capacidade e modo de ruptura)

Em vez das distribuições simplificadas de Broms, usa o **patamar de cada curva p-y**, p_lim(z). Com
P(z) = ∫p dz e A(z) = ∫p·z dz, a carga de colapso é o **menor** valor entre os mecanismos (teorema do limite superior):

| topo | mecanismo | equações |
|---|---|---|
| livre | rígido (curta) | H = 2P(zr) − P(L) ; H·e + 2A(zr) − A(L) = 0 |
| livre | rótula plástica (longa) | H = P(f) ; H·e + A(f) = Mu |
| engastado | translação (curta) | H = P(L), se A(L) ≤ Mu |
| engastado | intermediário | rótula no topo + giro rígido: −Mu + 2A(zr) − A(L) = 0 ; H = 2P(zr) − P(L) |
| engastado | duas rótulas (longa) | H = P(f) ; A(f) = 2·Mu |

A carga do caso é **H = f·Hu**, com f entre 0,05 e 0,80, e é por isso que quase todos os casos convergem e as
cargas são de serviço plausíveis para cada estaca.

### 4. Comprimento crítico (curta × longa pelo p-y)

`Lc` = menor L em que o deslocamento no topo fica a no máximo 5% acima do da estaca "infinita"
(mesmos D, EI, solo, H, M e topo; a estaca infinita é alongada até y estabilizar em 0,1%). Encontrado por
bisseção em log L. Estaca **curta** se L < Lc. Também sai `razao_y_yinf` = y(L)/y(∞), que é um rótulo contínuo.

Lc **depende do nível de carga** (a não linearidade reduz a rigidez do solo e aumenta Lc), ao contrário dos
critérios elásticos L/T ≥ 4 ou L/R ≥ 3,5.

### 5. Sorteio dos casos

| variável | faixa |
|---|---|
| estaca de concreto (70%) | D ∈ {0,25 … 1,50 m}; fck 20–40 MPa; Ec = 5600√fck (NBR 6118); EI = ψ·Ec·πD⁴/64 com ψ = 0,35–1,0 (fissuração); Mu ≈ κ·fck·D³, κ = 0,04–0,10 |
| tubo de aço (30%) | D 0,15–1,0 m; t = D/30 a D/100 (≥ 6,35 mm); fy 250–355 MPa; Mu = momento plástico |
| L | L/D log-uniforme de 4 a 60, com 2 ≤ L ≤ 40 m |
| solo | 1 (50%), 2 (35%) ou 3 camadas (15%), interfaces entre 0,15L e 0,85L; NA de 0 a 6 m |
| argila mole (35%) | su0 2–20 kPa (superfície) ou 8–35 kPa, crescendo 0,5–2 kPa/m; γ 13–17; ε50 típico ±30% |
| areia (40%) | φ 28–40°; γ 17–20,5 |
| argila rija (25%) | su 50–250 kPa (+0 a 5 kPa/m); γ 18–21; ε50 típico ±30% |
| topo | livre (55%) ou engastado (45%) |
| excentricidade | livre: e = 0 (35%) ou log-uniforme 0,2–10 m; M = H·e |
| carga | estática (70%) ou cíclica (30%) |
| H | f·Hu, f uniforme 0,05–0,80 |

---

## Arquivos gerados (`saida/`)

- **`casos.csv`** (`;` e vírgula decimal, abre no Excel): uma linha por caso com
  - entradas: material, `L_m`, `D_m`, `L_D`, `EI_kNm2`, `Mu_kNm`, fck/ψ/κ ou t/fy, solo da camada superficial
    (`solo_sup`, `su0_sup_kPa`, `dsu_sup`, `phi_sup`, `eps50_sup`, `gamma_sup`, `esp_sup_m`), `n_camadas`, `NA_m`,
    `descricao_solo`, `topo`, `carga`, `e_m`, `H_kN`, `M_kNm`, `fracao_Hu`;
  - Broms generalizado: `Hu_kN`, `modo_broms`, `Hu_curta_kN`, `Hu_longa_kN`, `Hu_interm_kN`, `z_giro_broms_m`, `z_rotula_broms_m`;
  - **rótulos p-y**: `y_topo_mm`, `y_topo_D`, `rot_topo_rad`, `M_topo_kNm`, `Mmax_kNm`, `z_Mmax_m`, `z_Mmax_L`,
    `Mmax_fuste_kNm`, `z_Mmax_fuste_m`, `Vmax_kN`, `z_y0_m`, `Mmax_Mu`;
  - **curta × longa**: `Lc_m`, `L_Lc`, `y_inf_mm`, `razao_y_yinf`, `classe_py`;
  - controle: `convergiu`, `n_iter`, `motivo`, `tempo_s`, `semente`, `divisao` (treino/validação/teste 80/10/10,
    estratificada por solo superficial × topo).
- **`camadas.csv`**: uma linha por camada (tipo, topo, base, γ, su0, dsu, ε50, φ).
- **`diagramas.npz`**: matrizes [n_casos × 101] em z/L de 0 a 1: `y_m`, `M_kNm`, `V_kN`, `p_kN_m` (mais `z_L`, `id`, `L_m`, `divisao`).
- **`log_execucao.txt`**.

`M_topo` e `Mmax` no engastado: o máximo absoluto costuma ser o momento de engaste (z = 0); o pico de sinal
oposto no fuste está em `Mmax_fuste_kNm` / `z_Mmax_fuste_m`.

```python
from py_sim.banco import carregar
meta, d = carregar("saida")
treino = meta[meta.divisao == "treino"]
```

Qualquer caso é refeito com `gerar_caso(semente, id)` (semente por caso: `SeedSequence([semente, id])`).

## Análises (`analisar.py`)

| figura | conteúdo |
|---|---|
| F1 | curvas p-y de Matlock (estática e cíclica), API e Welch & Reese em 3 profundidades |
| F2 | tabela de verificação contra Hetényi e Matlock & Reese (em `resumo.md`) |
| F3 | distribuições de y/D, Mmáx/Mu e z(Mmáx)/L por solo e por topo |
| F4 | y(L)/y(∞) × L/Lc colorido pelo modo de Broms; profundidade do Mmáx no fuste × Lc |
| F5 | diagramas normalizados (y/y_topo, M/Mmáx × z/L), faixa de percentis 10–90, curtas e longas |
| F6 | surrogate de gradient boosting para y no topo, Mmáx, z(Mmáx) e rotação; classificador curta × longa |

### Resultados iniciais (2000 casos, semente 2026, teste = 200 casos)

Rodada de 04/12/2026.

- **Verificação (F2)**: diferença < 0,01% para Hetényi (k constante) e < 0,35% para os coeficientes de
  Matlock & Reese (k = nh·z), que são tabelados com 3 algarismos.
- 100% dos casos convergiram; mediana de y no topo = 7,3 mm (1,3% de D); Mmáx/Mu > 1 em ~8% dos casos.
- **Curta × longa**: 29% curtas e 71% longas pelo p-y. Contando o mecanismo intermediário do engastado como "curta", Broms e o critério de deslocamento concordam
  em 92% dos casos (o intermediário é "curta" pelo p-y em 198 de 234 casos); 97 estacas
  que Broms chama de longas (a rótula governa a ruptura) ainda são curtas em serviço pelo deslocamento.
- **Surrogate** (só com os dados de entrada): R² = 0,99 em log Mmáx (erro mediano de 7%), 0,89 em log y no
  topo (27%), 0,76 na rotação. O classificador de curta × longa acerta 93,5% (balanceado), contra 88,3% usando
  o modo de Broms como previsão. O erro do y no topo vem principalmente das camadas abaixo da superficial,
  que o conjunto de atributos ainda não descreve.

---

## Métodos simplificados × p-y (`comparar_metodos.py`)

Cada caso do banco é recalculado pelos métodos que o projetista usa, com os parâmetros da **camada superficial**
(os mapas usam só os casos homogêneos, 2569 de 5000; `--todos` inclui os de 2 e 3 camadas). A referência é o p-y.

| método | entrega | solo |
|---|---|---|
| Broms (1964a, b), fórmulas fechadas | Hu e modo (curta, intermediária, longa) | areia: 3·Kp·γ'·D·z; argila: 9·su·D abaixo de 1,5D |
| Miche (1930) | y0 = 2,40·H·T³/EI; Mmáx = 0,79·H·T a 1,32T | topo livre, só H, L/T ≥ 4 |
| nh + Matlock & Reese (1960) | y(z), θ, M(z) para qualquer L/T, livre ou engastado, H e M | areia e argila mole (k = nh·z) |
| Hetényi (1946) | idem, viga finita com k constante | argila rija |

Os coeficientes Ay, By, Am, Bm de Matlock & Reese são reproduzidos pelo próprio solver em modo linear
(conferido: 2,435 / 0,772 / 0,93), o que vale para qualquer L/T, não só os valores tabelados.

**Dois jeitos de obter a rigidez do solo** (a diferença entre eles já é um resultado):

- **tabelado**, como o projetista faz:
  - areia: nh de Terzaghi (1955) por compacidade, seca ou submersa: 2,2 / 6,6 / 17,6 e 1,3 / 4,4 / 10,7 MN/m³
    (fofa φ < 30°, média 30–36°, compacta > 36°);
  - argila mole: nh de Davisson (1970), 0,35 MN/m³ (su < 12,5 kPa) ou 0,70 MN/m³;
  - argila rija: k de Terzaghi (k_s1 = 27/54/108 MN/m³ para su 50–100/100–200/> 200 kPa),
    k_h = k_s1·0,305/(1,5D);
- **calibrado pelo módulo E**, a partir dos mesmos parâmetros-base do p-y, em três variantes do módulo:

  | variante | argila (ν = 0,5) | areia: Hardening Soil, Brinkgreve et al. (2010) |
  |---|---|---|
  | E50 (`cal`) | E50 = su/ε50 | E50ref = 60 000·RD kPa, ν = 0,3 |
  | Eur (`ur`) | Eur = 3·E50 | Eur,ref = 180 000·RD kPa, ν = 0,2 |
  | E0 (`e0`) | E0 = 3·G0, G0 = 500·su | G0,ref = 60 000 + 68 000·RD kPa, E0 = 2,4·G0, ν = 0,2 |

  com RD = (φ − 28)/12,5, E = Eref·(σ'3/100)^m, m = 0,7 − RD/3,2 e σ'3 = (1 − sen φ)·σ'v;
  - Es(z) de Vesic (1961), Es = 0,65·(E·D⁴/EI)^(1/12)·E/(1 − ν²), ajustado como nh·z em 0–2T ou como
    k médio em 0–2R.

Profundidade representativa de su e γ' para Broms e para as tabelas: z_rep = min(L, 10D).

Saídas: **`saida/metodos.csv`** (um caso por linha: nh/k e T de cada versão, y0, rotação, Mmáx, z(Mmáx) e o pico
no fuste de cada método, Hu e modo de Broms clássico, e as razões `r_*` = método / p-y), **`resumo_metodos.md`** e:

| figura | conteúdo |
|---|---|
| G1 | y0 elástico / p-y × nível de carga H/Hu (tabelado e as três calibrações) |
| G2 | y0 / p-y × L/T (ou L/R) |
| G3 | Mmáx / p-y × nível de carga e × L/T |
| G4 | z(Mmáx) / p-y, topo livre e engastado (pico no fuste) |
| G5 | Hu de Broms clássico / Hu com o p_lim do p-y, por solo e topo, e × L/D |
| G6 | **mapa de erro**: mediana de y0 tabelado / p-y em L/T × nível de carga, um painel por solo |
| G7 | **as quatro rigidezes lado a lado** (tabelada, E50, Eur, E0): mediana de y0 / p-y × nível de carga, por solo |

### Primeiros resultados (banco de 5000 casos, 2569 homogêneos)

Razão = método / p-y, mediana (percentis 10–90):

| solo | método | y0 | Mmáx | z(Mmáx) |
|---|---|---|---|---|
| areia | nh tabelado + M&R | 1,81 (1,18–2,65) | 1,11 (0,94–1,33) | 1,19 |
| areia | nh calibrado pelo E | 4,54 (2,58–9,89) | 1,38 | 1,52 |
| argila mole | nh tabelado + M&R | 1,54 (0,61–5,68) | 1,07 (0,90–1,47) | 1,00 |
| argila mole | nh calibrado pelo E | 6,02 (2,69–27,6) | 1,27 | 1,25 |
| argila rija | Hetényi tabelado | 2,68 (1,20–11,4) | 1,03 (0,79–1,68) | 1,26 |
| argila rija | Hetényi calibrado pelo E | 1,94 (0,85–8,05) | 0,99 | 1,14 |

**Qual módulo?** Mediana de y0 / p-y por nível de carga H/Hu (G7):

| solo | rigidez | ≤ 0,2 | 0,2–0,4 | 0,4–0,6 | 0,6–0,8 | y0 em geral (p10–p90) |
|---|---|---|---|---|---|---|
| areia | tabelado | 2,17 | 1,97 | 1,76 | 1,52 | 1,81 (1,18–2,65) |
| areia | E50 | 4,96 | 5,09 | 4,11 | 3,94 | 4,54 (2,58–9,89) |
| areia | Eur | 2,29 | 2,27 | 1,87 | 1,74 | 2,05 (1,24–3,75) |
| areia | **E0** | **1,08** | **1,02** | **0,82** | **0,72** | **0,88 (0,52–1,31)** |
| argila mole | tabelado | 4,64 | 2,06 | 1,25 | 0,82 | 1,54 (0,61–5,68) |
| argila mole | E50 | 17,8 | 8,08 | 4,99 | 3,19 | 6,02 (2,69–27,6) |
| argila mole | Eur | 7,05 | 3,12 | 1,83 | 1,22 | 2,21 (1,02–9,02) |
| argila mole | E0 | 1,15 | 0,50 | 0,29 | 0,22 | 0,38 (0,15–1,16) |
| argila rija | tabelado | 11,0 | 4,06 | 2,05 | 1,46 | 2,68 (1,20–11,4) |
| argila rija | E50 | 7,84 | 2,89 | 1,39 | 1,03 | 1,94 (0,85–8,05) |
| argila rija | Eur | 3,31 | 1,22 | 0,58 | 0,43 | 0,84 (0,36–3,35) |
| argila rija | E0 | 1,51 | 0,59 | 0,29 | 0,20 | 0,41 (0,17–1,53) |

- **Areia:** o E0 de pequenas deformações reproduz o p-y do API dentro de ±30% em todo o intervalo de carga
  (o tanh do API é quase linear até cargas médias, com inclinação inicial k·z). O Eur fica no nível do nh tabelado
  de Terzaghi, e o E50 é ~4× flexível demais.
- **Argilas:** nenhum módulo único serve para todas as cargas. O E0 acerta só nas cargas baixas e fica rígido
  demais (0,2–0,3) acima de 40% de Hu. O E50 (argila rija) e o Eur (argila mole) acertam perto de 60–80% de Hu.
  O módulo "certo" cai com a carga, como as curvas de Matlock (y^1/3) e Welch & Reese (y^1/4) mandam. Para o
  artigo, isso sustenta uma rigidez dependente do nível de deformação, e não uma escolha fixa entre E50, Eur e E0.
- O Mmáx muda pouco com a rigidez escolhida (0,67 a 1,38 nas medianas), porque depende de T elevado a 1, e não a 3.

- **O Mmáx é robusto e o y0 não.** Os métodos elásticos acertam o Mmáx dentro de ~10% na mediana, mas o y0 varia
  de 1,5 a 6 vezes o do p-y.
- **O erro de y0 depende sobretudo do nível de carga, não de L/T** (G1, G6). Em argila mole, o nh tabelado
  superestima o y0 4,6× até 20% de Hu, acerta perto de 50% de Hu e passa a subestimar (0,82) acima de 60% de Hu.
  Em argila rija, Hetényi superestima 11× nas cargas baixas. Isso vem das curvas de Matlock e Welch & Reese, muito
  rígidas para y pequeno (expoentes 1/3 e 1/4). Na areia, o erro é mais uniforme (1,5 a 2,2).
- **"Calibrado pelo E50" fica ainda mais flexível** em areia e argila mole: o E50 do HS a baixa tensão e o
  su/ε50 dão um nh 2 a 4 vezes menor que o tabelado. Ver acima a comparação com Eur e E0.
- **Hu**: o Broms clássico fica a −16% a +7% do Broms generalizado na mediana. Ele é conservador em argila rija
  (0,84 no topo livre) e na areia engastada (0,92). Na argila mole há uma cauda contrária (até 1,7×), porque o
  9·su·D de Broms ignora a redução de Matlock perto da superfície.
- **Modo de Broms clássico × p-y**: das estacas que Broms chama de longas, 158 (9%) ainda são curtas pelo
  deslocamento.

## Verificações (`testes/`)

1. Hetényi, topo livre: y0, θ0, M(0) = M e V(0) = H.
2. Hetényi, topo engastado: y0 e M0 = −H/2β.
3. Matlock & Reese (k = nh·z): y0 = 2,435HT³/EI, Mmáx = 0,772HT a 1,32T; engastado y0 = 0,93HT³/EI e M0 = −0,93HT.
4. Equilíbrio global no caso não linear: ∫p dz = H e ∫p·z dz = −M.
5. Convergência de malha (200 × 800 trechos: < 1% em y e Mmáx).
6. Curvas p-y: patamares de Matlock (8y50) e Welch & Reese (16y50), continuidade da cíclica em 3y50, inclinação inicial k·z do API, simetria.
7. C1, C2, C3 do API para φ = 30° (1,91; 2,67; 28,7).
8. Broms generalizado contra soluções fechadas: p constante (0,414pL), p ∝ z (0,130cL²), translação, rótula
   e o mecanismo intermediário do engastado.
9. p-y coerente com Hu: estaca rígida converge a 0,9Hu e rompe a 1,1Hu.
10. Comprimento crítico coerente e banco reprodutível; rótulos com sinais e limites corretos.
11. Broms clássico: fórmulas de livro (areia livre e engastada, argila longa) e continuidade entre curta e intermediária.
12. Miche coincide com Matlock & Reese para estaca longa; Hetényi semi-infinito.
13. nh tabelado e calibrado coerentes com a compacidade.
14. Variantes do módulo: E0 > Eur > E50 dão nh e k calibrados na mesma ordem.

## Limitações (para escrever no artigo)

- **k do API** é uma tabela aproximada da figura do API, ancorada nos valores de Reese et al. (1974) para areia
  fofa/média/compacta. Conferir no API RP 2A (ou no ISO 19901-4) antes de publicar.
- Perto da superfície, com D pequeno, a curva do API não é monótona em z (o fator A cai até 0,9 em z = 2,6D e o k
  muda no NA): o p(z) pode mostrar uma pequena ondulação. É do modelo, não da malha.
- **Welch & Reese** vale para argila rija **acima** do NA. No banco ela é usada também abaixo do NA
  (o LPILE usaria Reese, Cox & Koop 1975, que amolece mais). Sem versão cíclica.
- Camadas: cada nó usa a curva da sua camada (sem o método de Georgiadis 1983 para a influência da camada de cima).
- EI constante (sem fissuração progressiva nem rótula plástica no p-y); por isso Mmáx/Mu pode passar de 1,
  e o banco guarda essa razão como rótulo. Mu do concreto é uma aproximação (κ·fck·D³).
- Sem carga axial (efeito P-Δ), sem grupo (p-multipliers), sem efeito de diâmetro grande (PISA).
- Cíclica = curvas degradadas de Matlock e do API; não há acúmulo de rotação com o número de ciclos.
- Solos tropicais/residuais não têm curva p-y própria aqui; o próximo passo é gerar o perfil a partir do SPT.

## Estrutura

```
py_sim/
  curvas_py.py    Matlock, API (C1–C3, k), Welch & Reese; reação última
  solo.py         perfil em camadas → σ'v e parâmetros em cada nó
  estaca.py       viga sobre molas não lineares (diferenças finitas, banda 4+4), média tributária, malha
  capacidade.py   Broms generalizado e comprimento crítico pelo p-y
  metodos.py      Broms clássico, Miche, nh + Matlock & Reese, Hetényi; nh/k tabelado e calibrado pelo E
  caso.py         sorteio e solução de um caso (reprodutível por semente)
  banco.py        geração em paralelo, gravação e leitura
exemplo.py  gerar_banco.py  analisar.py  comparar_metodos.py
testes/test_modelo.py
```

## Referências

- API RP 2A-WSD (2014). *Planning, designing and constructing fixed offshore platforms — working stress design*, 22nd ed.
- Broms, B.B. (1964a, b). Lateral resistance of piles in cohesive / cohesionless soils. *J. Soil Mech. Found. Div.*, ASCE, 90(SM2, SM3).
- Hetényi, M. (1946). *Beams on Elastic Foundation*. University of Michigan Press.
- Matlock, H. (1970). Correlations for design of laterally loaded piles in soft clay. *Proc. 2nd OTC*, Houston, paper 1204.
- Matlock, H. & Reese, L.C. (1960). Generalized solutions for laterally loaded piles. *J. Soil Mech. Found. Div.*, ASCE, 86(SM5).
- O'Neill, M.W. & Murchison, J.M. (1983). *An evaluation of p-y relationships in sands*. Report to API, Univ. of Houston.
- Reese, L.C., Cox, W.R. & Koop, F.D. (1974). Analysis of laterally loaded piles in sand. *Proc. 6th OTC*, Houston, paper 2080.
- Reese, L.C. & Van Impe, W.F. (2011). *Single Piles and Pile Groups Under Lateral Loading*, 2nd ed. CRC Press.
- Brinkgreve, R.B.J., Engin, E. & Engin, H.K. (2010). Validation of empirical formulas to derive model parameters for sands. *NUMGE 2010*, Trondheim.
- Davisson, M.T. (1970). Lateral load capacity of piles. *Highway Research Record* 333.
- Miche, R.J. (1930). Investigation of piles subject to horizontal forces. *Journal of the School of Engineering*, Giza, 4.
- Terzaghi, K. (1955). Evaluation of coefficients of subgrade reaction. *Géotechnique*, 5(4), 297–326.
- Vesic, A.S. (1961). Bending of beams resting on isotropic elastic solid. *J. Eng. Mech. Div.*, ASCE, 87(EM2).
- Welch, R.C. & Reese, L.C. (1972). *Laterally loaded behavior of drilled shafts*. Research Report 3-5-65-89, Univ. of Texas at Austin.
- ABNT NBR 6118 (2023). Projeto de estruturas de concreto (Eci = 5600√fck).

Referências escritas de memória: conferir volume, número e páginas antes de publicar.

## Próximos passos sugeridos

- Perfis a partir do SPT (reaproveitando o dados-sim-spt) com correlações SPT → su, φ, nh e a dispersão resultante.
- Rigidez elástica degradada com o nível de carga (secante iterada sobre E0 com curva de degradação); Hu por critério único (H para y0 = 0,1D) no p-y.
- Validar nas provas de carga clássicas (Mustang Island, Sabine River, Manor) e comparar com o PLAXIS 3D.
- Atributos das camadas inferiores no surrogate; rede sobre o perfil inteiro.
- Ruptura estrutural (EI não linear, M-φ), carga axial e p-multipliers de grupo.
