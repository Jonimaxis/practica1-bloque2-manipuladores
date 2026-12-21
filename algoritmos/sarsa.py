import numpy as np

from politicas import POLITICAS, actualizar_epsilon, greedy


def entrenar(env, params, rng):
    n_estados, n_acciones = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_estados, n_acciones))
    historial = {"recompensa": [], "pasos": [], "epsilon": [], "delta_q": []}

    alpha, gamma = params["alpha"], params["gamma"]
    nombre_politica = params["politica"]
    elegir = POLITICAS[nombre_politica]
    epsilon = params["eps_inicial"]

    for _ in range(params["episodios"]):
        # Parámetro de exploración del episodio: ε en ε-greedy, τ en softmax (greedy no usa ninguno)
        parametro = params["tau"] if nombre_politica == "softmax" else epsilon

        estado, _ = env.reset(seed=int(rng.integers(1_000_000)))
        accion = elegir(Q[estado], rng, parametro)            # A: primera acción con la política
        terminado = truncado = False
        recompensa_total, pasos, suma_delta = 0.0, 0, 0.0

        while not (terminado or truncado):
            estado_sig, recompensa, terminado, truncado, _ = env.step(accion)   # R, S'

            if terminado:
                # s' terminal (meta o agujero): no hay futuro, su valor es 0
                objetivo = recompensa
            else:
                # A': la acción que de verdad se va a tomar en s', elegida ANTES de actualizar.
                # Si el episodio se ha truncado por límite de pasos, s' NO es terminal y se sigue
                # estimando su valor con Q.
                accion_sig = elegir(Q[estado_sig], rng, parametro)
                objetivo = recompensa + gamma * Q[estado_sig, accion_sig]

            delta = alpha * (objetivo - Q[estado, accion])
            Q[estado, accion] += delta

            recompensa_total += recompensa
            pasos += 1
            suma_delta += abs(delta)
            if not terminado:
                estado, accion = estado_sig, accion_sig        # la acción elegida es la que se ejecuta

        historial["recompensa"].append(recompensa_total)
        historial["pasos"].append(pasos)
        historial["epsilon"].append(parametro)
        historial["delta_q"].append(suma_delta / pasos)       # cuánto cambia Q → convergencia

        epsilon = actualizar_epsilon(epsilon, params)

    def politica(estado):
        return greedy(Q[estado], rng)

    politica.Q = Q          # por si se quiere analizar la tabla aprendida (V(s) = max Q, flechas...)
    historial["Q"] = Q      # para la gráfica de la tabla Q y para guardarla
    return politica, historial
