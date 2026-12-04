"""
config.py — TODOS los parámetros de la práctica en un único sitio.

Es el único archivo que hace falta tocar para experimentar; el resto del código lee de aquí.

Organización:
    1. Ajustes generales (semillas, procesos, carpetas)
    2. Entornos (FrozenLake determinista, FrozenLake resbaladizo, LunarLander) y discretización
    3. Parámetros de los algoritmos tabulares (Monte Carlo, SARSA, Q-Learning) por entorno
    4. Parámetros de DQN por entorno
    5. Experimentos (qué se compara en cada entorno)
    6. Agente final de LunarLander
"""

# =============================================================================================
# 1. AJUSTES GENERALES
# =============================================================================================
SEMILLAS = [1, 2, 3]          # cada configuración se entrena con estas semillas (media ± desviación)
N_PROCESOS = 15               # entrenamientos en paralelo (nº de núcleos - 1 aprox.)
CARPETA_RESULTADOS = "resultados"   # caché de entrenamientos, figuras y tablas
REENTRENAR = False                  # True = ignorar la caché y volver a entrenar todo
SEMILLA_EVAL = 10_000_000           # semillas de evaluación distintas de las de entrenamiento

ALGORITMOS = ["montecarlo", "sarsa", "qlearning", "dqn"]
POLITICAS = ["greedy", "epsilon_greedy", "softmax"]

# =============================================================================================
# 2. ENTORNOS
# =============================================================================================
#   eval_cada / eval_episodios: cada cuántos episodios se evalúa la política greedy y con cuántos
#   umbral_exito: recompensa a partir de la cual un episodio cuenta como "éxito"
#   umbral_convergencia: "episodios hasta convergencia" = 1er episodio con media móvil ≥ este valor
#   ventana: tamaño de la media móvil de las gráficas
ENTORNOS = {
    # Fase inicial que pide el profesor: FrozenLake 4x4 determinista
    "frozenlake": {
        "id": "FrozenLake-v1", "map_name": "4x4", "is_slippery": False,
        "eval_cada": 100, "eval_episodios": 20, "umbral_exito": 1.0,
        "umbral_convergencia": 0.9, "ventana": 100,
    },
    # El mismo con hielo resbaladizo (no determinista): la acción elegida solo se ejecuta con prob. 1/3
    "frozenlake_resbaladizo": {
        "id": "FrozenLake-v1", "map_name": "4x4", "is_slippery": True,
        "eval_cada": 500, "eval_episodios": 200, "umbral_exito": 1.0,
        "umbral_convergencia": 0.3, "ventana": 500,
    },
    # Entorno elegido. Acciones discretas (4); observación CONTINUA de 8 valores:
    #   [x, y, vx, vy, ángulo, vel. angular, pata izq. en contacto, pata der. en contacto]
    "lunarlander": {
        "id": "LunarLander-v3", "max_pasos": 1000,
        "eval_cada": 500, "eval_episodios": 50, "umbral_exito": 200,
        "umbral_convergencia": 100, "ventana": 200,
    },
}

# Los métodos TABULARES (Monte Carlo, SARSA, Q-Learning) necesitan estados discretos: en LunarLander
# cada variable continua se corta en intervalos con estos "bordes" (k bordes → k+1 intervalos).
# DQN NO usa esto: recibe directamente la observación continua.
DISCRETIZACIONES = {
    # 3 intervalos por variable → 3^6 · 2 · 2 = 2916 estados (la que mejor resultado da)
    "gruesa_3": {
        "x":     [-0.2, 0.2],
        "y":     [0.2, 0.6],
        "vx":    [-0.2, 0.2],
        "vy":    [-0.5, -0.2],
        "angulo": [-0.15, 0.15],
        "vang":  [-0.2, 0.2],
    },
    # 4 intervalos por variable → 4^6 · 4 = 16384 estados
    "media_4": {
        "x":     [-0.3, 0.0, 0.3],
        "y":     [0.1, 0.4, 0.8],
        "vx":    [-0.3, 0.0, 0.3],
        "vy":    [-0.6, -0.3, -0.1],
        "angulo": [-0.2, 0.0, 0.2],
        "vang":  [-0.3, 0.0, 0.3],
    },
    # 6-7 intervalos por variable → 403.368 estados (demasiado fina para tabular)
    "fina_6": {
        "x":     [-0.4, -0.2, -0.07, 0.07, 0.2, 0.4],
        "y":     [0.05, 0.15, 0.3, 0.6, 1.0],
        "vx":    [-0.5, -0.2, -0.05, 0.05, 0.2, 0.5],
        "vy":    [-1.0, -0.5, -0.3, -0.15, -0.05, 0.05],
        "angulo": [-0.4, -0.2, -0.07, 0.07, 0.2, 0.4],
        "vang":  [-0.5, -0.2, -0.05, 0.05, 0.2, 0.5],
    },
}

# =============================================================================================
# 3. PARÁMETROS DE LOS ALGORITMOS TABULARES (y comunes con DQN)
# =============================================================================================
#   alpha: tasa de aprendizaje α (SARSA y Q-Learning; Monte Carlo no la usa: Q = media de los retornos)
#   gamma: factor de descuento γ (miope ≈ 0, visionario ≈ 1)
#   q_inicial: valor inicial de Q (alto = "optimista" → el agente explora aunque sea greedy)
#   ε-greedy: ε decae de eps_inicial a eps_min durante la fracción 'eps_fraccion_decaimiento' de los
#             episodios y luego se queda en eps_min (siempre queda algo de exploración)
#   softmax: τ decae de tau_inicial a tau_min igual que ε (τ alto = casi aleatorio, bajo = casi greedy)
PARAMS = {
    "frozenlake": {
        "algoritmo": "qlearning", "politica": "epsilon_greedy",
        "alpha": 0.1, "gamma": 0.95, "q_inicial": 0.0,
        "eps_inicial": 1.0, "eps_min": 0.1, "eps_fraccion_decaimiento": 0.5, "tipo_decaimiento": "lineal",
        "tau_inicial": 1.0, "tau_min": 0.05,
        "episodios": 2000,
    },
    "frozenlake_resbaladizo": {
        "algoritmo": "qlearning", "politica": "epsilon_greedy",
        "alpha": 0.05, "gamma": 0.99, "q_inicial": 0.0,
        "eps_inicial": 1.0, "eps_min": 0.1, "eps_fraccion_decaimiento": 0.5, "tipo_decaimiento": "lineal",
        "tau_inicial": 1.0, "tau_min": 0.05,
        "episodios": 20000,
    },
    "lunarlander": {
        "discretizacion": "gruesa_3",
        "algoritmo": "sarsa", "politica": "epsilon_greedy",
        "alpha": 0.1, "gamma": 0.99, "q_inicial": 0.0,
        "eps_inicial": 1.0, "eps_min": 0.05, "eps_fraccion_decaimiento": 0.6, "tipo_decaimiento": "lineal",
        "tau_inicial": 50.0, "tau_min": 1.0,
        "episodios": 10000,
    },
}

# =============================================================================================
# 4. PARÁMETROS DE DQN (se aplican ENCIMA de PARAMS[entorno] cuando algoritmo = "dqn")
# =============================================================================================
#   lr: tasa de aprendizaje de la red (Adam)       capas_ocultas: neuronas de cada capa oculta
#   batch: tamaño del minibatch                    buffer: tamaño de la memoria de repetición
#   inicio_aprendizaje: pasos de experiencia antes de empezar a entrenar la red
#   entrenar_cada: cada cuántos pasos se hace una actualización de la red
#   actualizar_objetivo_cada: cada cuántos pasos se copia la red a la red objetivo
DQN = {
    "frozenlake": {
        "lr": 1e-3, "capas_ocultas": [32], "batch": 32, "buffer": 5000,
        "inicio_aprendizaje": 200, "entrenar_cada": 1, "actualizar_objetivo_cada": 100,
        "episodios": 600, "eps_fraccion_decaimiento": 0.5,
    },
    "frozenlake_resbaladizo": {
        "lr": 5e-4, "capas_ocultas": [64], "batch": 64, "buffer": 20000,
        "inicio_aprendizaje": 1000, "entrenar_cada": 1, "actualizar_objetivo_cada": 500,
        "episodios": 5000, "eps_fraccion_decaimiento": 0.5,
    },
    "lunarlander": {
        "lr": 5e-4, "capas_ocultas": [128, 128], "batch": 64, "buffer": 100_000,
        "inicio_aprendizaje": 5000, "entrenar_cada": 4, "actualizar_objetivo_cada": 1000,
        "episodios": 1500, "eps_fraccion_decaimiento": 0.3, "eps_min": 0.02,
        "tau_inicial": 5.0, "tau_min": 0.05,
    },
}
DQN_EVAL_CADA = {"frozenlake": 50, "frozenlake_resbaladizo": 250, "lunarlander": 100}

# =============================================================================================
# 5. EXPERIMENTOS
#    {entorno: {nombre_experimento: [(etiqueta, cambios respecto a PARAMS[entorno]), ...]}}
# =============================================================================================
# Algoritmos que se prueban en cada entorno (en LunarLander los tabulares usan la discretización)
ALGORITMOS_POR_ENTORNO = {
    "frozenlake": ALGORITMOS,
    "frozenlake_resbaladizo": ALGORITMOS,
    "lunarlander": ALGORITMOS,
}


def _algoritmos_politicas(entorno):
    return [(f"{alg}|{pol}", {"algoritmo": alg, "politica": pol})
            for alg in ALGORITMOS_POR_ENTORNO[entorno] for pol in POLITICAS]


EXPERIMENTOS = {
    "frozenlake": {
        "algoritmos_politicas": _algoritmos_politicas("frozenlake"),
        "gamma": [(f"γ={g}", {"gamma": g}) for g in (0.5, 0.9, 0.95, 0.99)],
    },
    "frozenlake_resbaladizo": {
        "algoritmos_politicas": _algoritmos_politicas("frozenlake_resbaladizo"),
    },
    "lunarlander": {
        "algoritmos_politicas": _algoritmos_politicas("lunarlander"),
        # Solo tabulares: ¿cuánto hay que discretizar? (resolución vs. nº de visitas por estado)
        "discretizacion": [(n, {"discretizacion": n}) for n in DISCRETIZACIONES],
        # Barridos de parámetros sobre la configuración base (SARSA + ε-greedy)
        "alpha": [(f"α={a}", {"alpha": a}) for a in (0.01, 0.05, 0.1, 0.3, 0.5)],
        "gamma": [(f"γ={g}", {"gamma": g}) for g in (0.5, 0.9, 0.95, 0.99, 0.999)],
        "epsilon": [
            ("ε_min=0.01", {"eps_min": 0.01}),
            ("ε_min=0.05", {"eps_min": 0.05}),
            ("ε_min=0.1", {"eps_min": 0.1}),
            ("ε_min=0.2", {"eps_min": 0.2}),
            ("ε fijo=0.1", {"eps_inicial": 0.1, "eps_min": 0.1}),
            ("ε exponencial", {"tipo_decaimiento": "exponencial"}),
            ("decae en 30% eps", {"eps_fraccion_decaimiento": 0.3}),
            ("decae en 10% eps", {"eps_fraccion_decaimiento": 0.1}),
        ],
        "tau": [
            (f"τ0={t0}, τmin={tm}", {"politica": "softmax", "tau_inicial": t0, "tau_min": tm})
            for t0, tm in ((5.0, 0.1), (10.0, 0.5), (50.0, 0.1), (50.0, 1.0), (50.0, 5.0))
        ],
        # Política greedy pura: ¿de dónde sale su exploración? (recompensas casi siempre negativas
        # → Q0 = 0 ya es "optimista")
        "q_inicial": [
            (f"greedy, Q0={q}", {"politica": "greedy", "q_inicial": q}) for q in (-100.0, 0.0, 50.0)
        ],
    },
}

# =============================================================================================
# 6. AGENTE FINAL DE LUNARLANDER (mejor configuración de los experimentos)
#    Solo los CAMBIOS respecto a PARAMS["lunarlander"] (+ DQN["lunarlander"] si algoritmo = "dqn").
#    DQN + ε-greedy: mejor recompensa greedy (≈230), más éxito (≈79 %) y converge en ≈500 episodios.
# =============================================================================================
PARAMS_FINAL = {"algoritmo": "dqn", "politica": "epsilon_greedy"}
SEMILLA_FINAL = 1
EVAL_FINAL_EPISODIOS = 200

# Demo visual del agente final (abre una ventana de pygame)
MOSTRAR_DEMO = False
DEMO_EPISODIOS = 3

# True = abrir las ventanas de matplotlib al final de cada script (las figuras se guardan siempre)
MOSTRAR_FIGURAS = True
