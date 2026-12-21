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
