# dados-sim-curvas-py — estacas sob carga horizontal por curvas p-y, em lote

> Série **artigos-dados** · pasta local `C:\Users\User\artigos-dados\dados-sim-curvas-py` · situação em 06/12/2026: **banco de 5000 casos, surrogate e comparação com métodos simplificados prontos; artigo a escrever**

## Tema

Banco **rotulado** de estacas carregadas lateralmente. Cada caso é uma viga sobre molas não lineares resolvida por
diferenças finitas (o mesmo modelo do COM624/LPILE), com curvas p-y de **Matlock** (argila mole), **Reese/API**
(areia) e **Welch & Reese** (argila rija), variando L, D, EI, solo (1 a 3 camadas), H, M e o topo (livre ou
engastado). Saem deslocamento e rotação no topo, Mmáx e sua profundidade, cortante, e a classificação curta × longa
por dois critérios independentes. O banco treina um **surrogate** (gradient boosting) e serve de referência para
medir o erro dos **métodos simplificados** (Broms, Miche, nh + Matlock & Reese, Hetényi).

## Objetivos

- Gerar um banco p-y rotulado, verificado contra soluções fechadas (Hetényi; Matlock & Reese).
- Comparar os critérios de estaca curta × longa (comprimento crítico pelo p-y × mecanismo de Broms).
- Treinar um surrogate para y no topo, Mmáx, z(Mmáx) e rotação.
- Medir o erro dos métodos simplificados em relação ao p-y, com rigidez tabelada e calibrada (E50, Eur, E0).

## Procedimento

1. Solver em diferenças finitas com média tributária e iteração secante (`py_sim/estaca.py`); curvas em `py_sim/curvas_py.py`.
2. Sorteio de casos (`py_sim/caso.py`, `py_sim/solo.py`) e geração paralela do banco (`gerar_banco.py`, 5000 casos, semente 2026).
3. Análises F1–F6 e surrogate (`analisar.py`).
4. Métodos simplificados aplicados a todos os casos homogêneos (`comparar_metodos.py`, `py_sim/metodos.py`) → figuras G1–G7 e `resumo_metodos.md`.

## Principais resultados até agora

- Verificação: < 0,01 % contra Hetényi e < 0,35 % contra Matlock & Reese.
- 29 % curtas e 71 % longas pelo p-y; Broms e o critério de deslocamento concordam em 92 %.
- Surrogate: R² = 0,99 em log Mmáx (erro mediano 7 %), 0,89 em log y no topo; curta × longa com 93,5 % de acerto.
- Métodos simplificados (razão método/p-y, mediana): y0 com nh tabelado 1,81 (areia) e 1,54 (argila mole); Mmáx 1,07–1,11. A escolha do módulo para calibrar o nh muda o y0 de 0,4 a 6 vezes o p-y.

## Organização do repositório

| caminho | conteúdo |
|---|---|
| `README.md` | introdução e rascunho do artigo |
| `ROADMAP.md, DECISOES.md` | etapas e decisões |
| `py_sim/` | solver, curvas p-y, solo, casos, banco, capacidade e métodos simplificados |
| `gerar_banco.py, exemplo.py, analisar.py, comparar_metodos.py` | geração, exemplo e análises |
| `resultados/` | resumos e tabelas (cópia de `saida/`) |
| `figuras/` | figuras do artigo |
| `testes/` | verificações contra soluções fechadas |
| `referencias/, docs/` | referências ABNT; manual técnico anterior e regras COBRAMSEG |

## Relação com outros repositórios

- **dados-sim-forca-horizontal** é o artigo "métodos simplificados × p-y × PLAXIS 3D" (projeto separado, por decisão do autor). Atenção: `comparar_metodos.py` deste repositório já faz a parte "métodos simplificados × p-y" em lote, e o dados-sim-forca-horizontal tem outro solver p-y com mais curvas. **Sobreposição a resolver:** sugestão — este repositório fica com o **banco + surrogate** (artigo de ML) e o dados-sim-forca-horizontal com **métodos × p-y × PLAXIS 3D**, importando o banco daqui.
- **dados-sim-spt**: próximo passo previsto é gerar perfis a partir do SPT.

---

# Rascunho do artigo — formato COBRAMSEG 2026

> Regras em [`docs/COBRAMSEG2026.md`](docs/COBRAMSEG2026.md): **4 a 8 páginas**, template oficial, sem divulgação comercial, resumo + abstract, referências ABNT. Texto entre **[colchetes]** indica o que falta escrever; o restante já é texto de rascunho a partir dos resultados do repositório.

**Tema do congresso sugerido:** Fundações / inteligência artificial em geotecnia

**Título:** Banco sintético de estacas sob carga horizontal por curvas p-y: surrogate de aprendizado de máquina e o erro dos métodos simplificados

**Title:** Synthetic database of laterally loaded piles from p-y curves: machine-learning surrogate and the error of simplified methods

**Autores:** [AUTORES — nome completo, filiação (instituição/empresa), cidade, e-mail; coautores, se houver]

## RESUMO

[RESUMO — um parágrafo com contexto, objetivo, método, principais números e conclusão; mesmo conteúdo do abstract; conferir o limite de palavras no template (sugestão: até 200 palavras)]

[Rascunho] Foram gerados 5000 casos de estacas sob carga horizontal pelo método das curvas p-y (Matlock, API e Welch
& Reese), variando geometria, rigidez, solo em até três camadas, carga e condição de topo. O solver foi verificado
contra as soluções de Hetényi e de Matlock & Reese (erro < 0,35 %). Um modelo de gradient boosting treinado só com os
dados de entrada previu o momento máximo com R² = 0,99 e o deslocamento no topo com R² = 0,89, e classificou estacas
curtas e longas com 93,5 % de acerto. Aplicados ao mesmo banco, os métodos simplificados com coeficiente de reação
tabelado superestimaram o deslocamento no topo em cerca de 1,5 a 1,8 vez, e a escolha do módulo usado para calibrar
o coeficiente mudou essa razão de 0,4 a 6. [completar]

**PALAVRAS-CHAVE:** Estacas; carga horizontal; curvas p-y; aprendizado de máquina; Broms.

## ABSTRACT

[ABSTRACT — tradução fiel do resumo para o inglês, depois que o resumo estiver fechado]

**KEYWORDS:** Piles; lateral load; p-y curves; machine learning; Broms.

## 1 INTRODUÇÃO

[INTRODUÇÃO — o que colocar: carga horizontal decide fundações de torres, trackers solares, postes; métodos de projeto usuais; objetivo; 0,6 página]

## 2 FUNDAMENTAÇÃO TEÓRICA

[FUNDAMENTAÇÃO — o que colocar: viga sobre molas, curvas p-y, Broms, Miche, nh de Terzaghi + Matlock & Reese, Hetényi; 1 página]

## 3 METODOLOGIA

[METODOLOGIA — o que colocar: solver e verificação (tabela), sorteio do banco (faixas), surrogate (atributos, divisão treino/teste), métodos simplificados e as variantes de rigidez; 1,4 página]

## 4 RESULTADOS E DISCUSSÃO

[RESULTADOS — o que colocar: Fig. 3 (curta × longa), Fig. 5 (surrogate), Fig. 6–7 e tabela de razões dos métodos; 3,1 páginas]

![Fig. 3](figuras/Fig03_curta_longa.png)

![Fig. 5](figuras/Fig05_surrogate.png)

| solo | método | y0 / p-y | Mmáx / p-y |
|---|---|---|---|
| areia | nh + Matlock & Reese, tabelado | 1,81 (1,18–2,65) | 1,11 (0,94–1,33) |
| areia | Miche, tabelado | 1,74 (1,05–2,52) | 1,17 (0,88–1,37) |
| argila mole | nh + Matlock & Reese, tabelado | 1,54 (0,61–5,68) | 1,07 (0,90–1,47) |
| argila rija | Hetényi, tabelado | 2,68 (1,20–11,35) | 1,03 (0,79–1,68) |

**Tabela 2.** Razão método/p-y: mediana (percentis 10–90), casos homogêneos.

![Fig. 6](figuras/Fig06_metodos_y0_nivel_carga.png)

[completar: Mmáx é bem previsto pelos métodos lineares, y0 não; efeito do nível de carga; recomendação]

## 5 CONCLUSÕES

[CONCLUSÕES — o que colocar: 3 a 5 conclusões com números; limitações (EI constante, sem grupo, sem cíclico acumulado, solos tropicais); 0,4 página]

## AGRADECIMENTOS

[AGRADECIMENTOS — opcional; instituições, licenças de software, quem cedeu dados]

## REFERÊNCIAS BIBLIOGRÁFICAS

[REFERÊNCIAS — ABNT NBR 6023, ordem alfabética; só o que for citado no texto. Lista de trabalho em [`referencias/REFERENCIAS.md`](referencias/REFERENCIAS.md)]

## Orçamento de páginas (meta: 8 páginas no template)

| parte | páginas | figuras/tabelas |
|---|---|---|
| Título, resumo, abstract | 0,6 | — |
| 1 Introdução | 0,6 | — |
| 2 Fundamentação | 1,0 | — |
| 3 Metodologia | 1,4 | Tabela 1 |
| 4 Resultados | 3,1 | Figs. 3, 5, 6, 7; Tabela 2 |
| 5 Conclusões | 0,4 | — |
| Referências | 0,9 | — |

