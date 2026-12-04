"""
discretizador.py — Convierte la observación continua de LunarLander en un estado discreto.

Todavía NO está conectado a entornos.py: en la estructura actual LunarLander solo se usa con DQN.
Si se decide usar los tabulares en LunarLander, habría que envolver el entorno con
DiscretizadorLunar(env, "gruesa_3") en crear_entorno().

Los algoritmos tabulares (SARSA...) guardan un valor Q(s,a) por cada par (estado, acción) en una matriz, así que
necesita que el estado sea un número entero. LunarLander da 8 números:

    [x, y, vx, vy, ángulo, vel. angular, pata izquierda tocando (0/1), pata derecha tocando (0/1)]

Cada una de las 6 variables continuas se corta en intervalos ("bins") con unos bordes:
    bordes = [-0.2, 0.2]  →  3 intervalos:  (-∞, -0.2) | [-0.2, 0.2) | [0.2, +∞)
y las dos patas ya son 0/1. Con los índices de intervalo de las 8 variables se forma un único
entero (como un número en base mixta) con np.ravel_multi_index.

Compromiso de la discretización (hay que justificarlo en la memoria):
  - Pocos intervalos → pocos estados, cada uno se visita mucho y Q se aprende rápido, pero
    estados físicamente distintos (p. ej. bajar despacio o deprisa) se confunden.
  - Muchos intervalos → más resolución, pero el nº de estados crece como k^6 y la mayoría casi
    no se visita: Q se queda sin aprender en ellos y el aprendizaje es mucho más lento.

Los bordes se han elegido mirando los percentiles de las observaciones con una política
aleatoria (200 episodios) y siendo más finos cerca de 0, donde está la zona "buena"
(centrado, recto y bajando despacio). Percentiles 5 % – 95 % obtenidos:
    x ∈ [-0.59, 0.55]   y ∈ [0.08, 1.53]   vx ∈ [-1.01, 0.97]
    vy ∈ [-1.40, 0.17]  ángulo ∈ [-0.69, 0.85]   vel. angular ∈ [-0.37, 0.41]
"""

import numpy as np
from gymnasium import ObservationWrapper
from gymnasium.spaces import Discrete

VARIABLES = ["x", "y", "vx", "vy", "angulo", "vang"]

DISCRETIZACIONES = {
    # 3 intervalos por variable → 3^6 · 2 · 2 = 2.916 estados
    "gruesa_3": {
        "x":      [-0.2, 0.2],
        "y":      [0.25, 0.8],
        "vx":     [-0.2, 0.2],
        "vy":     [-0.4, -0.1],
        "angulo": [-0.15, 0.15],
        "vang":   [-0.2, 0.2],
    },
    # 4 intervalos por variable → 4^6 · 4 = 16.384 estados
    "media_4": {
        "x":      [-0.3, 0.0, 0.3],
        "y":      [0.1, 0.4, 0.9],
        "vx":     [-0.3, 0.0, 0.3],
        "vy":     [-0.6, -0.3, -0.1],
        "angulo": [-0.2, 0.0, 0.2],
        "vang":   [-0.3, 0.0, 0.3],
    },
    # 5 intervalos por variable → 5^6 · 4 = 62.500 estados
    "fina_5": {
        "x":      [-0.4, -0.1, 0.1, 0.4],
        "y":      [0.05, 0.2, 0.5, 1.0],
        "vx":     [-0.4, -0.1, 0.1, 0.4],
        "vy":     [-0.8, -0.4, -0.2, -0.05],
        "angulo": [-0.3, -0.1, 0.1, 0.3],
        "vang":   [-0.4, -0.1, 0.1, 0.4],
    },
}


class DiscretizadorLunar(ObservationWrapper):
    """Wrapper de Gymnasium: el agente recibe un entero en lugar de los 8 floats."""

    def __init__(self, env, nombre="gruesa_3"):
        super().__init__(env)
        bordes = DISCRETIZACIONES[nombre]
        self.bordes = [np.array(bordes[v]) for v in VARIABLES]
        self.tamanos = tuple(len(b) + 1 for b in self.bordes) + (2, 2)   # + las dos patas
        self.observation_space = Discrete(int(np.prod(self.tamanos)))
        self.obs_continua = None   # se guarda la observación original para métricas y gráficas

    def observation(self, obs):
        self.obs_continua = obs
        # np.digitize(valor, bordes) = índice del intervalo en el que cae el valor
        indices = [int(np.digitize(obs[i], b)) for i, b in enumerate(self.bordes)]
        indices += [int(obs[6] > 0.5), int(obs[7] > 0.5)]
        return int(np.ravel_multi_index(indices, self.tamanos))


if __name__ == "__main__":
    import gymnasium as gym

    for nombre in DISCRETIZACIONES:
        env = DiscretizadorLunar(gym.make("LunarLander-v3"), nombre)
        s, _ = env.reset(seed=0)
        print(f"{nombre:9s}: {env.observation_space.n:6d} estados | obs inicial "
              f"{np.round(env.obs_continua[:6], 2)} → estado {s}")
