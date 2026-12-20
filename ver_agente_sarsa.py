"""
ver_agente_sarsa.py — Ver jugar a un agente entrenado en un barrido de experimentos_sarsa.py.    Responsable: Mario

Cada barrido guarda los agentes que ha entrenado (pesos de cada valor y semilla) en un .npz dentro de
resultados/experimentos_sarsa/. Este script los carga y abre una ventana con el agente jugando
SIN explorar (greedy sobre lo aprendido), igual que en la evaluación.

    python ver_agente_sarsa.py                                  # último barrido, mejor valor y mejor semilla
    python ver_agente_sarsa.py resultados/experimentos_sarsa/XXX.npz
    python ver_agente_sarsa.py XXX.npz --valor softmax          # un valor concreto (su mejor semilla)
    python ver_agente_sarsa.py XXX.npz --valor 0.01 --semilla 2 --episodios 5
"""

import argparse
import glob
import json
import os

import gymnasium as gym
import numpy as np

import config
from algoritmos.sarsa_lineal import Caracteristicas
from experimentos_sarsa import ENTORNOS
from politicas import greedy


def leer_argumentos():
    p = argparse.ArgumentParser(description="Ver jugar a un agente de un barrido de SARSA")
    p.add_argument("archivo", nargs="?", default=None, help=".npz de un barrido (por defecto, el último)")
    p.add_argument("--valor", default=None, help="valor del parámetro barrido (por defecto, el mejor)")
    p.add_argument("--semilla", type=int, default=None, help="posición de la semilla en el barrido: 0, 1... (por defecto, la mejor)")
    p.add_argument("--episodios", type=int, default=3)
    return p.parse_args()


def cargar(archivo, valor=None, semilla=None):
    """Devuelve (datos, índice del valor, semilla, params) eligiendo los mejores si no se indican."""
    datos = np.load(archivo)
    valores = list(datos["valores"])
    eval_media = datos["eval_media"]                       # (n_valores, n_semillas)
    if valor is None:
        i = int(np.argmax(eval_media.mean(axis=1)))
    elif valor in valores:
        i = valores.index(valor)
    else:
        raise SystemExit(f"El valor '{valor}' no está en este barrido. Valores: {', '.join(valores)}")
    if semilla is None:
        semilla = int(np.argmax(eval_media[i]))
    elif not 0 <= semilla < eval_media.shape[1]:
        raise SystemExit(f"Semilla {semilla} fuera de rango (0..{eval_media.shape[1] - 1}).")
    return datos, i, semilla, json.loads(str(datos["params"][i]))


def crear_politica(algoritmo, pesos, env, params, rng):
    """Reconstruye la política greedy a partir de los pesos guardados."""
    if algoritmo == "sarsa":                               # tabla Q: estados × acciones
        return lambda estado: greedy(pesos[estado], rng)
    phi = Caracteristicas(env.observation_space, int(params.get("orden_fourier", 3)),
                          int(params.get("acoplamiento", 2)))
    return lambda estado: greedy(pesos @ phi(estado), rng)  # W: acciones × características


def main():
    args = leer_argumentos()
    archivo = args.archivo
    if archivo is None:
        candidatos = sorted(glob.glob(os.path.join(config.CARPETA_RESULTADOS, "experimentos_sarsa", "*.npz")))
        if not candidatos:
            raise SystemExit("No hay ningún barrido con agentes guardados. Lanza uno con interfaz_sarsa.py.")
        archivo = candidatos[-1]

    datos, i, semilla, params = cargar(archivo, args.valor, args.semilla)
    algoritmo, entorno, parametro = str(datos["algoritmo"]), str(datos["entorno"]), str(datos["parametro"])
    valor = str(datos["valores"][i])
    cfg = ENTORNOS[entorno]

    print(f"Barrido: {os.path.basename(archivo)}")
    print(f"Agente: {algoritmo} en {cfg['nombre']} · {parametro}={valor} · semilla {semilla + int(datos.get('primera_semilla', 0))}")
    print(f"En la evaluación del barrido sacó de media {datos['eval_media'][i, semilla]:.1f} "
          f"(media de las {datos['eval_media'].shape[1]} semillas de ese valor: {datos['eval_media'][i].mean():.1f})")
    print(f"Jugando {args.episodios} episodios sin explorar (cierra la ventana o Ctrl+C para parar)...\n")

    rng = np.random.default_rng(semilla)
    env = gym.make(**cfg["kwargs"], render_mode="human")
    politica = crear_politica(algoritmo, datos[f"pesos_{i}_{semilla}"], env, params, rng)
    try:
        for k in range(1, args.episodios + 1):
            estado, _ = env.reset(seed=int(rng.integers(1_000_000)))
            terminado = truncado = False
            total, pasos = 0.0, 0
            while not (terminado or truncado):
                estado, r, terminado, truncado, _ = env.step(politica(estado))
                total += r
                pasos += 1
            if entorno == "lunarlander":
                final = "aterriza (resuelto)" if total >= cfg["umbral_exito"] else (
                    "se acaba el tiempo" if truncado else "termina sin llegar a 200")
            else:
                final = "llega a la meta" if total >= cfg["umbral_exito"] else (
                    "se acaba el tiempo" if truncado else "cae en un agujero")
            print(f"  episodio {k}: recompensa {total:8.2f} en {pasos:4d} pasos · {final}")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
