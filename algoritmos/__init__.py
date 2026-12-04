"""
Un archivo por algoritmo. TODOS cumplen el mismo contrato, para que main.py y graficas.py
funcionen igual con cualquiera de ellos:

    def entrenar(env, params, rng):
        ...
        return politica, historial

    env       entorno de Gymnasium (FrozenLake: estado entero; LunarLander: vector continuo, solo DQN)
    params    diccionario de config.PARAMS (+ config.PARAMS_DQN en DQN) con "politica" añadida
    rng       generador de números aleatorios (np.random.default_rng) → resultados repetibles

    politica  función estado -> acción: la política GREEDY aprendida (sin explorar)
    historial diccionario con una entrada por episodio de entrenamiento:
                  "recompensa": recompensa total del episodio
                  "pasos":      nº de pasos del episodio
                  "epsilon":    ε (o τ) usado en el episodio
              (estas tres son obligatorias; se pueden añadir más claves. Recomendada:
                  "Q": la tabla Q final (estados × acciones) → main.py dibuja la política
                       aprendida sobre el mapa de FrozenLake y la guarda para comparar)
              Todo el historial se guarda en resultados/<ejecución>/datos.npz.

Esqueleto mínimo de un episodio (lo que cambia entre algoritmos es CUÁNDO y CÓMO se actualiza Q):

    estado, _ = env.reset(seed=int(rng.integers(1_000_000)))
    terminado = truncado = False
    while not (terminado or truncado):
        accion = ...                                   # política (ε-greedy, softmax...)
        estado_sig, recompensa, terminado, truncado, _ = env.step(accion)
        ...                                            # SARSA / Q-Learning / DQN: actualizar aquí
        estado = estado_sig
    ...                                                # Monte Carlo: actualizar aquí, al final
"""
