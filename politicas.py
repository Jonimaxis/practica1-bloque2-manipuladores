"""
politicas.py — Políticas de selección de acción, COMPARTIDAS por los 4 algoritmos.

Fórmulas del Tema 1 (Bloque 2), "Políticas comunes", "Q-Learning: Softmax" y
"Balance exploración-explotación":

  - Voraz (greedy):  â = argmax_a Q(s, a)
  - ϵ-voraz:         con probabilidad ϵ ∈ [0, 1] una acción al azar; si no, â
  - Softmax:         P(a|s) = e^(Q(s,a)/τ) / Σ_b e^(Q(s,b)/τ)
                     τ grande → todas las acciones casi igual de probables (explora)
                     τ pequeño → casi siempre la de mayor Q (explota)
  - Decaimiento de ϵ tras cada episodio:  ϵ = ϵ·δ,  δ ∈ [0, 1]
                     (con un mínimo eps_min para no dejar nunca de explorar)

Todas reciben los valores Q de UN estado (un array con un valor por acción) y devuelven una
acción, así da igual que Q venga de una tabla (tabulares) o de una red neuronal (DQN).
"""

import numpy as np


def greedy(q_valores, rng, parametro=None):
    """Voraz: â = argmax_a Q(s, a). Los empates se deshacen al azar."""
    mejores = np.flatnonzero(q_valores == np.max(q_valores))
    return int(rng.choice(mejores))


def epsilon_greedy(q_valores, rng, epsilon):
    """ϵ-voraz: con probabilidad ϵ una acción al azar (explorar); si no, â (explotar)."""
    if rng.random() < epsilon:
        return int(rng.integers(len(q_valores)))
    return greedy(q_valores, rng)


def softmax(q_valores, rng, tau):
    """Softmax: elige cada acción con probabilidad P(a|s) = e^(Q(s,a)/τ) / Σ_b e^(Q(s,b)/τ)."""
    q = np.asarray(q_valores, dtype=float)
    # Restar el máximo no cambia las probabilidades (se simplifica en el cociente) pero evita
    # que e^(Q/τ) se desborde cuando Q/τ es grande.
    exponentes = np.exp((q - q.max()) / tau)
    probabilidades = exponentes / exponentes.sum()
    return int(rng.choice(len(q), p=probabilidades))


def actualizar_epsilon(epsilon, params):
    """ϵ del siguiente episodio: ϵ = ϵ·δ (δ = params["eps_decaimiento"]), sin bajar de eps_min."""
    return max(params["eps_min"], epsilon * params["eps_decaimiento"])


POLITICAS = {"greedy": greedy, "epsilon_greedy": epsilon_greedy, "softmax": softmax}
