import numpy as np

from politicas import POLITICAS, actualizar_epsilon, greedy


def entrenar(env, params, rng):
    n_estados, n_acciones = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_estados, n_acciones))
    historial = {"recompensa": [], "pasos": [], "epsilon": [], "delta_q": []}
    guardar_primera_solucion = params.get("guardar_q_primera_solucion", False)
    if guardar_primera_solucion:
        historial["Q_inicial"] = Q.copy()

    alpha, gamma = params["alpha"], params["gamma"]
    nombre_politica = params["politica"]
    elegir = POLITICAS[nombre_politica]
    epsilon = params["eps_inicial"]

    for episodio in range(1, params["episodios"] + 1):
        # ε se usa en ε-greedy y τ en softmax.
        parametro = params["tau"] if nombre_politica == "softmax" else epsilon

        estado, _ = env.reset(seed=int(rng.integers(1_000_000)))
        terminado = truncado = False
        recompensa_total, pasos, suma_delta = 0.0, 0, 0.0

        while not (terminado or truncado):
            accion = elegir(Q[estado], rng, parametro)
            estado_sig, recompensa, terminado, truncado, _ = env.step(accion)

            if terminado:
                objetivo = recompensa
            else:
                objetivo = recompensa + gamma * np.max(Q[estado_sig])

            delta = alpha * (objetivo - Q[estado, accion])
            Q[estado, accion] += delta

            recompensa_total += recompensa
            pasos += 1
            suma_delta += abs(delta)
            estado = estado_sig

        historial["recompensa"].append(recompensa_total)
        historial["pasos"].append(pasos)
        historial["epsilon"].append(parametro)
        historial["delta_q"].append(suma_delta / pasos)

        if (guardar_primera_solucion
                and "Q_primera_solucion" not in historial
                and recompensa_total >= params["umbral_exito"]):
            historial["Q_primera_solucion"] = Q.copy()
            historial["episodio_primera_solucion"] = episodio

        epsilon = actualizar_epsilon(epsilon, params)

    def politica(estado):
        return greedy(Q[estado], rng)

    politica.Q = Q
    historial["Q"] = Q
    return politica, historial
