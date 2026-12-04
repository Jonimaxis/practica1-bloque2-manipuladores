"""
qlearning.py — Q-Learning (off-policy TD(0)).    Responsable: ______

Actualización en CADA paso, con la MEJOR acción del siguiente estado (aunque luego no se tome):
    Q(s, a) ← Q(s, a) + α [ r + γ max_a' Q(s', a') − Q(s, a) ]
(si s' es terminal, el objetivo es solo r)

Contrato: ver algoritmos/__init__.py.
"""

import numpy as np

from politicas import POLITICAS, greedy


def entrenar(env, params, rng):
    n_estados, n_acciones = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_estados, n_acciones))
    historial = {"recompensa": [], "pasos": [], "epsilon": []}

    # TODO: bucle de episodios
    #   - elegir a con la política, ejecutarla y actualizar Q con la fórmula de arriba
    #   - rellenar historial en cada episodio
    raise NotImplementedError("Q-Learning sin implementar")

    def politica(estado):
        return greedy(Q[estado], rng)

    historial["Q"] = Q      # para la gráfica de la tabla Q y para guardarla
    return politica, historial
