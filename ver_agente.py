"""
ver_agente.py — Abre una ventana y muestra a un agente entrenado jugando en LunarLander.

    python ver_agente.py                              # agente final (config.PARAMS_FINAL), 3 episodios
    python ver_agente.py dqn epsilon_greedy 5         # otro algoritmo / política / nº de episodios
    python ver_agente.py sarsa epsilon_greedy
    python ver_agente.py aleatorio                    # política aleatoria, para comparar

Si ese agente ya se entrenó, se carga de resultados/cache (instantáneo); si no, se entrena primero.
"""

import sys

import numpy as np

import config
from algoritmos import evaluar
from entorno import CAUSAS, causa_terminal, crear_entorno
from experimentos import construir_params, entrenar_uno

ENTORNO = "lunarlander"

if __name__ == "__main__":
    args = sys.argv[1:]
    n_episodios = int(args[-1]) if args and args[-1].isdigit() else config.DEMO_EPISODIOS
    args = [a for a in args if not a.isdigit()]

    if args and args[0] == "aleatorio":
        params = construir_params(ENTORNO)
        rng = np.random.default_rng(0)
        politica = lambda s: rng.random(4)          # noqa: E731  (valores al azar → acción al azar)
        print("Política aleatoria")
    else:
        cambios = config.PARAMS_FINAL if not args else {"algoritmo": args[0], "politica": args[1] if len(args) > 1 else "epsilon_greedy"}
        params = construir_params(ENTORNO, cambios)
        print(f"Cargando agente {params['algoritmo']} + {params['politica']} (semilla {config.SEMILLA_FINAL})...")
        res = entrenar_uno((ENTORNO, params, config.SEMILLA_FINAL, True))
        politica = res["red"].q if params["algoritmo"] == "dqn" else res["Q"]

    env = crear_entorno(ENTORNO, params, render_mode="human")
    ev = evaluar(env, politica, n_episodios, semilla0=123, causa_fn=causa_terminal)
    env.close()
    for k in range(n_episodios):
        print(f"Episodio {k + 1}: recompensa {ev['recompensa'][k]:7.1f} | {int(ev['pasos'][k])} pasos | "
              f"{CAUSAS[ENTORNO][int(ev['causa'][k])]}")
