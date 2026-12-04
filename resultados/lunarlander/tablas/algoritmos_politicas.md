### LunarLander: algoritmos × políticas

| Configuración | Recompensa entreno (últ. 10 %) | % aterrizado (reposo) | Recompensa greedy | % éxito greedy (≥200) | Ep. convergencia (MA≥100) | Std recompensa | Tiempo (s) |
|---|---|---|---|---|---|---|---|
| montecarlo|greedy | -76.1 ± 12.1 | 2 | -80.2 ± 18.2 | 1 | nunca | 66.2 | 81 |
| montecarlo|epsilon_greedy | 43.6 ± 11.4 | 24 | 57.1 ± 6.3 | 23 | nunca | 115.6 | 132 |
| montecarlo|softmax | 47.6 ± 22.9 | 21 | 34.7 ± 28.5 | 15 | nunca | 102.4 | 151 |
| sarsa|greedy | 146.4 ± 3.8 | 74 | 127.9 ± 11.4 | 36 | 927 (3/3) | 115.4 | 515 |
| sarsa|epsilon_greedy | 131.3 ± 2.6 | 66 | 170.0 ± 25.1 | 53 | 5776 (3/3) | 130.1 | 417 |
| sarsa|softmax | 125.9 ± 27.9 | 68 | -41.7 ± 178.7 | 34 | 7514 (3/3) | 133.6 | 419 |
| qlearning|greedy | 146.4 ± 3.8 | 74 | 127.9 ± 11.4 | 36 | 927 (3/3) | 115.4 | 461 |
| qlearning|epsilon_greedy | 124.7 ± 9.9 | 59 | 107.1 ± 65.5 | 37 | 7103 (3/3) | 129.4 | 339 |
| qlearning|softmax | 79.0 ± 8.6 | 43 | -8.1 ± 120.6 | 27 | 9394 (3/3) | 137.1 | 200 |
| dqn|greedy | 188.0 ± 52.2 | 68 | 169.7 ± 25.5 | 49 | 671 (3/3) | 96.5 | 832 |
| dqn|epsilon_greedy | 249.3 ± 14.4 | 91 | 229.5 ± 34.9 | 79 | 495 (3/3) | 66.1 | 713 |
| dqn|softmax | 221.0 ± 18.7 | 70 | 175.1 ± 74.6 | 61 | 573 (3/3) | 81.3 | 784 |
