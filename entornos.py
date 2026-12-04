"""
entornos.py — Creación de los entornos.

  - FrozenLake 4x4 (determinista): el estado es un entero (0..15) → vale para una tabla Q.
  - LunarLander: la observación son 8 números reales (continua) → solo DQN puede usarla.
"""

import gymnasium as gym

import config


def comprobar_compatibilidad(nombre, algoritmo):
    """Los algoritmos tabulares no pueden trabajar con estados continuos: avisar con un mensaje claro."""
    if nombre in config.ENTORNOS_CONTINUOS and algoritmo in config.ALGORITMOS_TABULARES:
        raise SystemExit(f"'{algoritmo}' es tabular (necesita estados discretos) y '{nombre}' tiene "
                         f"observaciones continuas. En {nombre} usa --algoritmo dqn.")


def crear_entorno(nombre, render_mode=None):
    """Crea el entorno 'nombre' de config.ENTORNOS. render_mode="human" abre una ventana."""
    cfg = config.ENTORNOS[nombre]
    if nombre == "frozenlake":
        return gym.make(cfg["id"], map_name=cfg["map_name"], is_slippery=cfg["is_slippery"],
                        render_mode=render_mode)
    return gym.make(cfg["id"], render_mode=render_mode)
