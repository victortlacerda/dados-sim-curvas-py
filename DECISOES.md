# Registro de decisões — dados-sim-curvas-py

Cada entrada diz **o que** foi decidido, **por quê** e **onde** está no repositório.

### D01 — Diferenças finitas com média tributária de 5 subpontos por nó
- **Por quê:** sem ela o resultado pulava até ±10 % quando uma interface de camada atravessava um nó
- **Onde:** `py_sim/estaca.py`

### D02 — Malha h ≤ L/100, D/2 e R/25
- **Por quê:** convergência em estacas curtas e longas
- **Onde:** `py_sim/estaca.py`

### D03 — Ruptura quando y > 3D
- **Por quê:** o solo não equilibra a carga
- **Onde:** `py_sim/estaca.py`

### D04 — Dois critérios independentes de curta × longa (comprimento crítico p-y e Broms generalizado)
- **Por quê:** comparar o critério de projeto com o de comportamento
- **Onde:** `py_sim/capacidade.py`

### D05 — Métodos simplificados com rigidez tabelada e calibrada (E50, Eur, E0)
- **Por quê:** a diferença entre as duas já é resultado
- **Onde:** `py_sim/metodos.py`

### D06 — Welch & Reese usada também abaixo do NA (limitação declarada)
- **Por quê:** simplicidade; o LPILE usaria Reese, Cox & Koop 1975
- **Onde:** README técnico, Limitações

### D07 — `saida/` fora do Git; resumos e CSVs < 4 MB em `resultados/`; `diagramas.npz` (7,8 MB) fica no PC
- **Por quê:** regenerável pela semente 2026
- **Onde:** `.gitignore`, `resultados/`

### D08 — Estrutura padrão da série artigos-dados (README = introdução + rascunho do artigo; ROADMAP.md; DECISOES.md; docs/; figuras/; referencias/)
- **Por quê:** deixar todos os repositórios com a mesma cara e o artigo pronto para preencher no formato COBRAMSEG 2026
- **Onde:** raiz do repositório; regras em docs/COBRAMSEG2026.md

### D09 — O README técnico anterior foi preservado em docs/README_tecnico.md (links corrigidos)
- **Por quê:** o README da raiz passou a ser o texto do artigo; o manual de uso continua disponível
- **Onde:** docs/README_tecnico.md

### D10 — figuras/ guarda cópias numeradas na ordem do artigo; os scripts não foram alterados
- **Por quê:** organizar as imagens sem arriscar quebrar caminhos dos scripts já validados
- **Onde:** figuras/README.md (índice com legenda, origem e script) e organizar_figuras.py
