### FrozenLake 4x4 determinista: algoritmos × políticas

| Configuración | Recompensa entreno (últ. 10 %) | % meta | Recompensa greedy | % éxito greedy (≥1.0) | Ep. convergencia (MA≥0.9) | Std recompensa | Tiempo (s) |
|---|---|---|---|---|---|---|---|
| montecarlo|greedy | 1.0 ± 0.0 | 100 | 1.0 ± 0.0 | 100 | 122 (3/3) | 0.0 | 0 |
| montecarlo|epsilon_greedy | 0.9 ± 0.0 | 89 | 1.0 ± 0.0 | 100 | 1159 (3/3) | 0.3 | 0 |
| montecarlo|softmax | 1.0 ± 0.0 | 100 | 1.0 ± 0.0 | 100 | 1014 (3/3) | 0.0 | 1 |
| sarsa|greedy | 1.0 ± 0.0 | 100 | 1.0 ± 0.0 | 100 | 187 (3/3) | 0.0 | 1 |
| sarsa|epsilon_greedy | 0.9 ± 0.0 | 90 | 1.0 ± 0.0 | 100 | 1068 (3/3) | 0.3 | 1 |
| sarsa|softmax | 1.0 ± 0.0 | 100 | 1.0 ± 0.0 | 100 | 1068 (3/3) | 0.0 | 2 |
| qlearning|greedy | 1.0 ± 0.0 | 100 | 1.0 ± 0.0 | 100 | 187 (3/3) | 0.0 | 1 |
| qlearning|epsilon_greedy | 0.9 ± 0.0 | 90 | 1.0 ± 0.0 | 100 | 1023 (3/3) | 0.3 | 1 |
| qlearning|softmax | 1.0 ± 0.0 | 100 | 1.0 ± 0.0 | 100 | 898 (3/3) | 0.0 | 2 |
| dqn|greedy | 0.3 ± 0.5 | 33 | 0.3 ± 0.5 | 33 | 551 (1/3) | 0.0 | 10 |
| dqn|epsilon_greedy | 0.9 ± 0.0 | 87 | 1.0 ± 0.0 | 100 | 388 (3/3) | 0.3 | 2 |
| dqn|softmax | 1.0 ± 0.0 | 100 | 1.0 ± 0.0 | 100 | 320 (3/3) | 0.0 | 4 |
