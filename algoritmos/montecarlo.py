"""
montecarlo.py — Monte Carlo (versión del temario).    Responsable: ______

Pseudocódigo del temario:
    Q ← initialize(S, A) arbitrarily
    M ← initialize(S, A) as empty list
    while number of episodes is not reached:
        Generate trajectory (s0, a0, r1, s1, a1 ... rT, sT) ~ πQ
        G ← 0
        for t = T−1 to 0:
            G ← γ G + r_{t+1}
            M[s_t, a_t] ← append(G)
        for s ∈ S, a ∈ A:
            Q[s, a] ← mean(M[s, a])

Contrato: ver algoritmos/__init__.py.
"""

import numpy as np

from politicas import POLITICAS, greedy


def entrenar(env, params, rng):
    n_estados, n_acciones = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_estados, n_acciones))
    historial = {"recompensa": [], "pasos": [], "epsilon": []}

    # TODO: bucle de episodios siguiendo el pseudocódigo de arriba
    #   - elegir acciones con POLITICAS[params["politica"]](Q[estado], rng, epsilon)
    #   - guardar la trayectoria [(s, a, r), ...] y actualizar Q al FINAL del episodio
    #   - rellenar historial en cada episodio
    raise NotImplementedError("Monte Carlo sin implementar")

    def politica(estado):
        return greedy(Q[estado], rng)

    historial["Q"] = Q      # para la gráfica de la tabla Q y para guardarla
    return politica, historial
