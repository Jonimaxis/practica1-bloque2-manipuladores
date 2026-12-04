### FrozenLake 4x4 resbaladizo: algoritmos × políticas

| Configuración | Recompensa entreno (últ. 10 %) | % meta | Recompensa greedy | % éxito greedy (≥1.0) | Ep. convergencia (MA≥0.3) | Std recompensa | Tiempo (s) |
|---|---|---|---|---|---|---|---|
| montecarlo|greedy | 0.1 ± 0.0 | 6 | 0.1 ± 0.0 | 6 | nunca | 0.2 | 5 |
| montecarlo|epsilon_greedy | 0.1 ± 0.0 | 12 | 0.1 ± 0.0 | 15 | nunca | 0.3 | 6 |
| montecarlo|softmax | 0.1 ± 0.0 | 8 | 0.6 ± 0.1 | 64 | nunca | 0.3 | 9 |
| sarsa|greedy | 0.1 ± 0.0 | 6 | 0.1 ± 0.1 | 8 | nunca | 0.2 | 9 |
| sarsa|epsilon_greedy | 0.4 ± 0.0 | 38 | 0.7 ± 0.1 | 68 | 9461 (3/3) | 0.5 | 22 |
| sarsa|softmax | 0.1 ± 0.0 | 8 | 0.4 ± 0.2 | 38 | nunca | 0.3 | 18 |
| qlearning|greedy | 0.1 ± 0.0 | 6 | 0.1 ± 0.1 | 8 | nunca | 0.2 | 9 |
| qlearning|epsilon_greedy | 0.4 ± 0.0 | 39 | 0.7 ± 0.1 | 69 | 9554 (3/3) | 0.5 | 26 |
| qlearning|softmax | 0.3 ± 0.0 | 34 | 0.7 ± 0.0 | 71 | 10317 (3/3) | 0.5 | 33 |
| dqn|greedy | 0.1 ± 0.1 | 11 | 0.1 ± 0.1 | 10 | nunca | 0.3 | 29 |
| dqn|epsilon_greedy | 0.4 ± 0.0 | 40 | 0.7 ± 0.0 | 73 | 2544 (3/3) | 0.5 | 45 |
| dqn|softmax | 0.3 ± 0.0 | 31 | 0.7 ± 0.0 | 72 | 3902 (3/3) | 0.5 | 38 |
