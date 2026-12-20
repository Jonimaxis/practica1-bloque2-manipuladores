"""Experimentos de Monte Carlo.    Responsable: ______    (valores de partida: cambiadlos a vuestro gusto)"""

ALGORITMO = "montecarlo"

EXPERIMENTOS = {
    "gamma":    {"valores": [0.5, 0.8, 0.95, 0.99]},
    "eps_min":  {"valores": [0.01, 0.05, 0.1]},
    "tau":      {"valores": [0.01, 0.05, 0.1, 0.5, 1.0]},
    "politica": {"valores": ["greedy", "epsilon_greedy", "softmax"]},
}

FINAL = {}          # {} = la configuración de comun.BASE tal cual
