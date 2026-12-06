# Resumo do banco p-y

Casos convergidos: 5000

## F2. Verificação contra soluções fechadas

| grandeza                       |   diferenças finitas |   solução fechada |   erro (%) |
|:-------------------------------|---------------------:|------------------:|-----------:|
| Hetényi, livre, y0             |             0.004767 |          0.004767 |  -0.007373 |
| Hetényi, livre, θ0             |             0.00221  |          0.00221  |  -0.01085  |
| Hetényi, engastado, y0         |             0.001988 |          0.001988 |   0.006324 |
| Hetényi, engastado, M0         |           125.7      |        125.7      |  -0.006325 |
| Matlock & Reese, livre, y0     |             0.01111  |          0.01114  |  -0.2381   |
| Matlock & Reese, livre, Mmáx   |           161.4      |        161.4      |  -0.03032  |
| Matlock & Reese, engastado, y0 |             0.004243 |          0.004253 |  -0.2288   |
| Matlock & Reese, engastado, M0 |           193.9      |        194.5      |  -0.3136   |

## Rótulos

|              |   count |       mean |         std |        min |        25% |         50% |       75% |         max |
|:-------------|--------:|-----------:|------------:|-----------:|-----------:|------------:|----------:|------------:|
| y_topo_mm    |    5000 |  19.14     |   40.13     |  0.00317   |  2.711     |   7.305     |  18.62    | 823.1       |
| y_topo_D     |    5000 |   0.03058  |    0.05233  |  6.582e-06 |  0.004865  |   0.0129    |   0.03265 |   0.5643    |
| rot_topo_rad |    5000 |   0.004394 |    0.009039 | -6.424e-11 |  1.242e-14 |   0.0007967 |   0.00523 |   0.1228    |
| Mmax_kNm     |    5000 | 647.1      | 1281        |  0.2286    | 38.49      | 151.7       | 622       |   1.819e+04 |
| z_Mmax_L     |    5000 |   0.1197   |    0.1495   |  0         |  0         |   0.05154   |   0.2043  |   0.76      |
| Mmax_Mu      |    5000 |   0.4529   |    0.345    |  0.0002373 |  0.172     |   0.3849    |   0.654   |   1.969     |
| Lc_m         |    5000 |   6.474    |    3.925    |  0.7643    |  3.607     |   5.47      |   8.36    |  31.2       |
| L_Lc         |    5000 |   2.21     |    1.908    |  0.2672    |  0.9072    |   1.575     |   2.865   |  18.46      |

## Curta × longa: Broms generalizado (linhas) × critério de deslocamento p-y (colunas)

| modo_broms    |   curta |   longa |
|:--------------|--------:|--------:|
| curta         |     736 |      76 |
| intermediaria |     478 |      89 |
| longa         |     262 |    3359 |

## F6. Surrogate (gradient boosting, conjunto de teste)

| alvo               |    R² | erro mediano   |
|:-------------------|------:|:---------------|
| log y_topo         | 0.912 | 20.4%          |
| log Mmáx           | 0.995 | 6.5%           |
| z(Mmáx no fuste)/L | 0.782 | 0.024          |
| log rotação        | 0.856 | 19.4%          |

Classe curta/longa (p-y): acerto balanceado do classificador = 93.8% ; usando o modo de Broms como previsão = 89.5%
