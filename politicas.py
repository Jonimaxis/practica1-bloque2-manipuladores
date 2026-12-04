"""
politicas.py — Políticas de selección de acción, COMPARTIDAS por los 4 algoritmos.

Todas reciben los valores Q de un estado (un array con un valor por acción) y devuelven una acción.
Así da igual que Q venga de una tabla (tabulares) o de una red neuronal (DQN).
"""

import numpy as np


def greedy(q_valores, rng, parametro=None):
    """Siempre la acción con mayor Q (explotar). Los empates se deshacen al azar."""
    mejores = np.flatnonzero(q_valores == np.max(q_valores))
    return int(rng.choice(mejores))


def epsilon_greedy(q_valores, rng, epsilon):
    """Con probabilidad ε una acción aleatoria (explorar); si no, la greedy (explotar)."""
    # TODO: implementar (pista: rng.random() < epsilon)
    raise NotImplementedError


def softmax(q_valores, rng, tau):
    """Cada acción con probabilidad ∝ exp(Q / τ)."""
    # TODO: implementar (pista: restar np.max(q_valores) antes del exp para evitar overflow)
    raise NotImplementedError


def actualizar_epsilon(epsilon, params):
    """ε del siguiente episodio: decae pero nunca baja de eps_min (siempre algo de exploración)."""
    # TODO: implementar el decaimiento elegido en config.PARAMS
    raise NotImplementedError


POLITICAS = {"greedy": greedy, "epsilon_greedy": epsilon_greedy, "softmax": softmax}
