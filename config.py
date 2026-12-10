"""
config.py — Todos los parámetros del proyecto. Solo datos, nada de lógica.

Ningún otro archivo debería tener números "a mano": si un valor se puede querer cambiar, va aquí.

Este archivo es COMPARTIDO (está en git): aquí van los valores por defecto del equipo.
Para probar tus propios valores sin pisar a nadie, crea un config_local.py (git lo ignora)
con SOLO lo que quieras cambiar, por ejemplo:

    ALGORITMO = "sarsa"
    PARAMS["gamma"] = 0.5
    PARAMS["episodios"] = 5000

Se aplica al final de este archivo, así que sobrescribe lo de aquí. Cada ejecución guarda en su
config.json los valores que se usaron de verdad, así que las comparaciones siguen siendo fiables.
"""

import os

# ---------------------------------------------------------------------------------------------
# Qué se ejecuta (se puede sobrescribir desde la terminal: python main.py --algoritmo sarsa)
# ---------------------------------------------------------------------------------------------
ENTORNO = "frozenlake"        # "frozenlake" | "lunarlander"
ALGORITMO = "montecarlo"      # "montecarlo" | "sarsa" | "qlearning" | "dqn"
POLITICA = "epsilon_greedy"   # "greedy" | "epsilon_greedy" | "softmax"

SEMILLA = 42                  # para que los resultados se puedan repetir
EPISODIOS_EVALUACION = 100    # episodios para evaluar la política aprendida (sin explorar)

# Al terminar el entrenamiento se abre una ventana con el agente jugando con lo aprendido (sin explorar)
VER_AGENTE = True
EPISODIOS_VISUALES = 3
CARPETA_RESULTADOS = "resultados"   # cada ejecución se guarda en su propia carpeta (ver resultados.py)

# Recompensa mínima de un episodio de evaluación para contarlo como éxito
# (FrozenLake: llegar a la meta da 1; LunarLander: se considera resuelto a partir de 200)
UMBRAL_EXITO = {"frozenlake": 1.0, "lunarlander": 200.0}

# ---------------------------------------------------------------------------------------------
# Entornos
# ---------------------------------------------------------------------------------------------
ENTORNOS = {
    "frozenlake":  {"id": "FrozenLake-v1", "map_name": "4x4", "is_slippery": False},
    "lunarlander": {"id": "LunarLander-v3"},
}

# Algoritmos tabulares: guardan Q en una tabla, así que necesitan estados DISCRETOS.
# FrozenLake sí lo es; LunarLander no (8 valores continuos) → en LunarLander solo funciona DQN.
ALGORITMOS_TABULARES = ["montecarlo", "sarsa", "qlearning"]
ENTORNOS_CONTINUOS = ["lunarlander"]

# ---------------------------------------------------------------------------------------------
# Parámetros de aprendizaje (comunes a todos los algoritmos)
# ---------------------------------------------------------------------------------------------
PARAMS = {
    "episodios": 500,
    "alpha": 0.1,           # tasa de aprendizaje α (SARSA, Q-Learning; Monte Carlo del temario no la usa)
    "gamma": 0.95,          # factor de descuento γ (miope ≈ 0, visionario ≈ 1)

    # ε-greedy: explorar mucho al principio y explotar poco a poco, sin bajar nunca de eps_min
    "eps_inicial": 1.0,
    "eps_min": 0.1,
    "eps_decaimiento": 0.999,   # TODO (equipo): elegir cómo decae ε (multiplicativo, lineal...)

    # Softmax: τ alto = casi aleatorio, τ bajo = casi greedy
    "tau": 1.0,
}

# Parámetros propios de DQN (se añaden a PARAMS cuando ALGORITMO = "dqn")
PARAMS_DQN = {
    "lr": 1e-3,                     # tasa de aprendizaje de la red
    "capas_ocultas": [64, 64],
    "batch": 64,
    "buffer": 50_000,               # tamaño de la memoria de repetición
    "actualizar_objetivo_cada": 500,  # pasos entre copias a la red objetivo
}

# ---------------------------------------------------------------------------------------------
# Ajustes personales: config_local.py (no se sube a git) sobrescribe lo anterior si existe
# ---------------------------------------------------------------------------------------------
_config_local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_local.py")
if os.path.exists(_config_local):
    with open(_config_local, encoding="utf-8") as _f:
        exec(_f.read())
