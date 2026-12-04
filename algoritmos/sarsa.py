"""
sarsa.py — SARSA (on-policy TD(0)).    Responsable: ______

Actualización en CADA paso, con la acción a' que el agente va a tomar de verdad:
    Q(s, a) ← Q(s, a) + α [ r + γ Q(s', a') − Q(s, a) ]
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
    #   - elegir a con la política; en cada paso elegir a' en s' ANTES de actualizar
    #   - actualizar Q con la fórmula de arriba
    #   - rellenar historial en cada episodio
    raise NotImplementedError("SARSA sin implementar")

    def politica(estado):
        return greedy(Q[estado], rng)

    return politica, historial
