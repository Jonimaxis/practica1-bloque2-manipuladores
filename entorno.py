"""
entorno.py — Creación de los entornos (FrozenLake y LunarLander) y adaptación de sus observaciones.

  - Algoritmos TABULARES (Monte Carlo, SARSA, Q-Learning): necesitan un estado discreto (un entero)
    para indexar la tabla Q. FrozenLake ya lo es; en LunarLander, cuya observación es continua,
    se discretiza con DiscretizadorLunar.
  - DQN: aproxima Q con una red neuronal, que necesita un VECTOR de entrada. En LunarLander recibe
    la observación continua tal cual; en FrozenLake el estado se codifica en one-hot.
"""

from bisect import bisect_right

import gymnasium as gym
import numpy as np
from gymnasium import ObservationWrapper
from gymnasium.spaces import Box, Discrete

import config

VARIABLES = ["x", "y", "vx", "vy", "angulo", "vang"]

# Causas de fin de episodio (detección de estados terminales y qué los produce)
ATERRIZADO, ESTRELLADO, FUERA, TRUNCADO = 0, 1, 2, 3     # LunarLander
META, AGUJERO = 0, 1                                      # FrozenLake (mismo código 3 = truncado)
CAUSAS = {
    "lunarlander": {ATERRIZADO: "aterrizado (reposo)", ESTRELLADO: "estrellado",
                    FUERA: "fuera de límites", TRUNCADO: "truncado (límite de pasos)"},
    "frozenlake": {META: "meta", AGUJERO: "agujero", 2: "-", TRUNCADO: "truncado (límite de pasos)"},
}
CAUSAS["frozenlake_resbaladizo"] = CAUSAS["frozenlake"]


# ---------------------------------------------------------------------------------------------
# Wrappers de observación
# ---------------------------------------------------------------------------------------------
class DiscretizadorLunar(ObservationWrapper):
    """
    LunarLander para métodos tabulares: observación continua (8 floats) → estado discreto (entero).

    Cada una de las 6 variables continuas se asigna a un intervalo según sus 'bordes'
    (como np.digitize) y las dos patas se toman como 0/1. El estado es el número en "base mixta"
    de esos índices, así la tabla Q queda como una matriz [n_estados, n_acciones].
    """

    def __init__(self, env, bordes: dict):
        super().__init__(env)
        self.bordes = [list(map(float, bordes[v])) for v in VARIABLES]
        self.tamanos = [len(b) + 1 for b in self.bordes] + [2, 2]
        self.observation_space = Discrete(int(np.prod(self.tamanos)))
        self.obs_continua = None   # última observación sin discretizar (para métricas y gráficas)

    def observation(self, obs):
        self.obs_continua = obs
        estado = 0
        for i, b in enumerate(self.bordes):
            estado = estado * self.tamanos[i] + bisect_right(b, obs[i])
        estado = estado * 2 + (obs[6] > 0.5)
        estado = estado * 2 + (obs[7] > 0.5)
        return int(estado)

    def estado_a_indices(self, estado):
        """Inverso: estado entero → índice de intervalo de cada variable (para analizar la tabla Q)."""
        return np.unravel_index(estado, self.tamanos)


class ObservacionContinuaLunar(ObservationWrapper):
    """LunarLander para DQN: deja la observación continua tal cual (solo la guarda para las métricas)."""

    def __init__(self, env):
        super().__init__(env)
        self.obs_continua = None

    def observation(self, obs):
        self.obs_continua = obs
        return np.asarray(obs, dtype=np.float64)


class OneHot(ObservationWrapper):
    """FrozenLake para DQN: estado entero s → vector [0, ..., 1 (posición s), ..., 0]."""

    def __init__(self, env):
        super().__init__(env)
        self.n = env.observation_space.n
        self.observation_space = Box(0.0, 1.0, (self.n,), dtype=np.float64)

    def observation(self, s):
        v = np.zeros(self.n)
        v[int(s)] = 1.0
        return v


# ---------------------------------------------------------------------------------------------
# Creación de entornos
# ---------------------------------------------------------------------------------------------
def crear_entorno(entorno, params=None, render_mode=None):
    """
    entorno: "frozenlake" | "frozenlake_resbaladizo" | "lunarlander"
    params:  parámetros del agente (se mira 'algoritmo' y, en LunarLander, 'discretizacion')
    """
    params = params or config.PARAMS[entorno]
    cfg = config.ENTORNOS[entorno]
    es_dqn = params.get("algoritmo") == "dqn"

    if entorno.startswith("frozenlake"):
        env = gym.make(cfg["id"], map_name=cfg["map_name"], is_slippery=cfg["is_slippery"],
                       render_mode=render_mode, disable_env_checker=True)
        return OneHot(env) if es_dqn else env

    env = gym.make(cfg["id"], render_mode=render_mode, max_episode_steps=cfg["max_pasos"],
                   disable_env_checker=True)
    if es_dqn:
        return ObservacionContinuaLunar(env)
    return DiscretizadorLunar(env, config.DISCRETIZACIONES[params["discretizacion"]])


def causa_terminal(env, terminated, truncated):
    """
    Detecta por qué ha acabado el episodio, mirando el estado interno del simulador.
      FrozenLake:  meta (G) | agujero (H) | truncado
      LunarLander: fuera de límites (|x| ≥ 1, −100) | estrellado (el cuerpo toca el suelo, −100)
                   | aterrizado (el módulo se queda en reposo, +100) | truncado (1000 pasos)
    """
    if truncated and not terminated:
        return TRUNCADO
    base = env.unwrapped
    if hasattr(base, "desc"):                                  # FrozenLake
        fila, col = divmod(int(base.s), base.ncol)
        return META if base.desc[fila, col] == b"G" else AGUJERO
    if abs(env.obs_continua[0]) >= 1.0:
        return FUERA
    if base.game_over:
        return ESTRELLADO
    return ATERRIZADO
