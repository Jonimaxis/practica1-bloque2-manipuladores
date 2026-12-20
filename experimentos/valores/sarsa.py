"""Experimentos de SARSA.    Responsable: Mario"""

ALGORITMO = "sarsa"

EXPERIMENTOS = {
    "alpha":           {"valores": [1.0, 0.5, 0.1]},
    "gamma":           {"valores": [0.5, 0.8, 0.95, 0.99]},
    "eps_decaimiento": {"valores": [0.995, 0.999, 0.9995]},
    "eps_min":         {"valores": [0.01, 0.05, 0.1], "base": {"eps_decaimiento": 0.995}},
    "tau":             {"valores": [0.01, 0.05, 0.1, 0.5, 1.0]},
    "politica":        {"valores": ["greedy", "epsilon_greedy", "softmax"],
                        "base": {"eps_decaimiento": 0.995, "eps_min": 0.01}},
}

FINAL = {"eps_decaimiento": 0.995, "eps_min": 0.01}
