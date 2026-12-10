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

Idea: a diferencia de SARSA y Q-Learning, NO actualiza durante el episodio. Juega el episodio
entero con la política actual (πQ, p. ej. ε-greedy sobre Q) y al terminar calcula, recorriendo la
trayectoria hacia atrás, el retorno REAL G que se obtuvo desde cada (s, a). Q(s, a) es la media de
todos los retornos observados desde ese par. No usa α ni estimaciones de Q(s'): solo experiencia
real (sin "bootstrapping"). Por eso necesita que los episodios terminen.

Es "every-visit": si un par (s, a) aparece varias veces en el episodio, se guardan todos sus G.

Contrato: ver algoritmos/__init__.py.
"""

import numpy as np

from politicas import POLITICAS, actualizar_epsilon, greedy


def entrenar(env, params, rng):
    n_estados, n_acciones = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_estados, n_acciones))                            # Q ← initialize(S, A)
    M = [[[] for _ in range(n_acciones)] for _ in range(n_estados)]  # M ← listas vacías
    historial = {"recompensa": [], "pasos": [], "epsilon": []}

    gamma = params["gamma"]
    nombre_politica = params["politica"]
    elegir = POLITICAS[nombre_politica]
    epsilon = params["eps_inicial"]

    for _ in range(params["episodios"]):
        # Parámetro de exploración del episodio: ε en ε-greedy, τ en softmax (greedy no usa ninguno)
        parametro = params["tau"] if nombre_politica == "softmax" else epsilon

        # 1. Generar la trayectoria (s0, a0, r1, s1, a1, ..., rT, sT) siguiendo πQ
        trayectoria = []                                             # [(s_t, a_t, r_{t+1}), ...]
        estado, _ = env.reset(seed=int(rng.integers(1_000_000)))
        terminado = truncado = False
        while not (terminado or truncado):
            accion = elegir(Q[estado], rng, parametro)
            estado_sig, recompensa, terminado, truncado, _ = env.step(accion)
            trayectoria.append((estado, accion, recompensa))
            estado = estado_sig

        # 2. Recorrerla hacia atrás acumulando el retorno G y guardarlo en M[s_t, a_t]
        G = 0.0
        visitados = set()
        for estado, accion, recompensa in reversed(trayectoria):    # t = T−1 ... 0
            G = gamma * G + recompensa                               # G ← γG + r_{t+1}
            M[estado][accion].append(G)                              # M[s_t, a_t] ← append(G)
            visitados.add((estado, accion))

        # 3. Q[s, a] ← mean(M[s, a]). Solo cambian los pares que han recibido un G nuevo en este
        #    episodio, así que se recalculan solo esos (mismo resultado que recorrer todo S×A).
        for estado, accion in visitados:
            Q[estado, accion] = np.mean(M[estado][accion])

        historial["recompensa"].append(sum(r for _, _, r in trayectoria))
        historial["pasos"].append(len(trayectoria))
        historial["epsilon"].append(parametro)

        epsilon = actualizar_epsilon(epsilon, params)

    def politica(estado):
        return greedy(Q[estado], rng)

    historial["Q"] = Q      # para la gráfica de la tabla Q y para guardarla
    return politica, historial
