"""Experimentos de SARSA.    Responsable: Mario"""

ALGORITMO = "sarsa"

EXPERIMENTOS = {
    "gamma":    {"valores": [0.5, 0.8, 0.95, 0.99]},
    "eps_min":  {"valores": [0.01, 0.05, 0.1]},
    "tau":      {"valores": [0.01, 0.05, 0.1, 0.5, 1.0]},
    "politica": {"valores": ["greedy", "epsilon_greedy", "softmax"],
                 "base": {"eps_min": 0.01}},
}

FINAL = {"eps_min": 0.01}
