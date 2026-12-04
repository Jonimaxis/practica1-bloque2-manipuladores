"""
main.py — Punto de entrada único: entrena un algoritmo en un entorno, lo evalúa y dibuja resultados.

    python main.py                                         # usa lo que diga config.py
    python main.py --algoritmo sarsa --entorno frozenlake  # sobrescribe config.py
    python main.py --algoritmo qlearning --politica softmax --episodios 5000
    python main.py --entorno lunarlander --algoritmo dqn
    python main.py --no-ver                                # sin la ventana final
"""

import argparse
import importlib
import os

import matplotlib.pyplot as plt
import numpy as np

import config
import graficas
from entornos import comprobar_compatibilidad, crear_entorno


def leer_argumentos():
    p = argparse.ArgumentParser(description="Práctica 1 — Aprendizaje por refuerzo")
    p.add_argument("--entorno", default=config.ENTORNO, choices=list(config.ENTORNOS))
    p.add_argument("--algoritmo", default=config.ALGORITMO,
                   choices=["montecarlo", "sarsa", "qlearning", "dqn"])
    p.add_argument("--politica", default=config.POLITICA, choices=["greedy", "epsilon_greedy", "softmax"])
    p.add_argument("--episodios", type=int, default=config.PARAMS["episodios"])
    p.add_argument("--semilla", type=int, default=config.SEMILLA)
    p.add_argument("--ver", action=argparse.BooleanOptionalAction, default=config.VER_AGENTE,
                   help="ver al agente en una ventana al terminar (--no-ver para desactivarlo)")
    return p.parse_args()


def evaluar(env, politica, n_episodios, rng):
    """Ejecuta la política aprendida (sin explorar) y devuelve la recompensa de cada episodio."""
    recompensas = []
    for _ in range(n_episodios):
        estado, _ = env.reset(seed=int(rng.integers(1_000_000)))
        terminado = truncado = False
        total = 0.0
        while not (terminado or truncado):
            estado, r, terminado, truncado, _ = env.step(politica(estado))
            total += r
        recompensas.append(total)
    return np.array(recompensas)


def main():
    args = leer_argumentos()
    rng = np.random.default_rng(args.semilla)

    params = dict(config.PARAMS, episodios=args.episodios, politica=args.politica)
    if args.algoritmo == "dqn":
        params.update(config.PARAMS_DQN)

    # 1. Entorno
    comprobar_compatibilidad(args.entorno, args.algoritmo)
    env = crear_entorno(args.entorno)
    print(f"Entorno: {args.entorno} | estados: {env.observation_space} | acciones: {env.action_space}")

    # 2. Entrenamiento (el módulo algoritmos/<nombre>.py se carga según el argumento)
    modulo = importlib.import_module(f"algoritmos.{args.algoritmo}")
    print(f"Entrenando {args.algoritmo} ({args.politica}) durante {args.episodios} episodios...")
    politica, historial = modulo.entrenar(env, params, rng)
    env.close()

    # 3. Evaluación de la política aprendida (sin ventana, para que sea rápida)
    env_eval = crear_entorno(args.entorno)
    recompensas = evaluar(env_eval, politica, config.EPISODIOS_EVALUACION, rng)
    env_eval.close()
    print(f"Evaluación ({config.EPISODIOS_EVALUACION} episodios): "
          f"recompensa media {recompensas.mean():.2f} ± {recompensas.std():.2f}")

    # 4. Gráficas
    nombre = f"{args.entorno}_{args.algoritmo}_{args.politica}"
    graficas.curva_aprendizaje(historial, nombre,
                               os.path.join(config.CARPETA_RESULTADOS, f"{nombre}.png"))

    # 5. Comprobación visual: el agente juega unos episodios en una ventana con lo aprendido
    if args.ver:
        print(f"Mostrando {config.EPISODIOS_VISUALES} episodios en una ventana...")
        env_visual = crear_entorno(args.entorno, render_mode="human")
        for k, r in enumerate(evaluar(env_visual, politica, config.EPISODIOS_VISUALES, rng), 1):
            print(f"  episodio {k}: recompensa {r:.2f}")
        env_visual.close()

    plt.show()


if __name__ == "__main__":
    main()
