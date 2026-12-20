"""
lanzar.py — Entrena los experimentos de valores/<nombre>.py y guarda los datos para graficar.py.

    python experimentos/lanzar.py sarsa                  # todos los experimentos de SARSA
    python experimentos/lanzar.py sarsa alpha gamma      # solo esos parámetros
    python experimentos/lanzar.py generales              # alpha y decaimiento de ε (comun.GENERALES)
    python experimentos/lanzar.py sarsa final            # solo la configuración final (para comparar algoritmos)

Cada experimento se guarda en datos/<algoritmo>_<parámetro>.npz (si ya existía, lo sustituye). Esa carpeta
SÍ se sube a GitHub: así cualquiera puede dibujar los resultados de todos sin volver a entrenar.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # un núcleo por entrenamiento (van en paralelo)

import argparse
import importlib
import json
import multiprocessing
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, os.path.dirname(AQUI))      # algoritmos/, politicas.py y graficas.py están en la carpeta de arriba

import gymnasium as gym
import numpy as np

from valores import comun

CARPETA_DATOS = os.path.join(AQUI, "datos")
SOLUCIONES = [1, 10]        # en "final" se guarda también la tabla Q tras la 1ª y la 10ª vez que llega a la meta


def entrenar_y_evaluar(tarea):
    """Un entrenamiento + su evaluación sin explorar. Se ejecuta en otro proceso."""
    algoritmo, params, semilla = tarea
    rng = np.random.default_rng(semilla)
    env = gym.make(**comun.ENTORNO)
    politica, historial = importlib.import_module(f"algoritmos.{algoritmo}").entrenar(env, params, rng)
    recompensas, pasos = [], []
    for _ in range(comun.EPISODIOS_EVALUACION):
        estado, _ = env.reset(seed=int(rng.integers(1_000_000)))
        terminado = truncado = False
        total, n = 0.0, 0
        while not (terminado or truncado):
            estado, r, terminado, truncado, _ = env.step(politica(estado))
            total, n = total + r, n + 1
        recompensas.append(total)
        pasos.append(n)
    env.close()
    salida = {clave: np.asarray(historial[clave], dtype=np.float32) for clave in ("recompensa", "pasos", "epsilon")}
    salida |= {"eval_recompensa": np.array(recompensas), "eval_pasos": np.array(pasos)}
    if "Q" in historial:
        salida["Q"] = np.array(historial["Q"])
    return salida


def parametros(parametro, valor, base):
    params = {**comun.BASE, **base}
    if parametro != "final":
        params[parametro] = valor
    if parametro == "tau":
        params["politica"] = "softmax"              # τ solo tiene sentido con softmax
    return params


def comprobar(algoritmo, parametro, base):
    """Errores típicos, antes de ponerse a entrenar."""
    desconocidos = [p for p in [parametro, *base] if p not in comun.BASE and p != "final"]
    if desconocidos:
        raise ValueError(f"Parámetros desconocidos: {desconocidos}. Existen: {', '.join(comun.BASE)}")
    cambiados = [p for p in comun.FIJOS if p != parametro and base.get(p, comun.BASE[p]) != comun.BASE[p]]
    if cambiados:
        raise ValueError(f"{', '.join(cambiados)}: fijado para todos en valores/comun.py, no se puede cambiar.")
    if parametro in comun.FIJOS and parametro not in comun.GENERALES.get(algoritmo, {}):
        raise ValueError(f"{parametro} está fijado para todos en valores/comun.py: no se prueba con {algoritmo}.")
    politica = {**comun.BASE, **base}["politica"]
    if parametro in ("eps_min", "eps_decaimiento") and politica != "epsilon_greedy":
        raise ValueError(f"Con la política {politica}, {parametro} no hace nada.")


def ejecutar(algoritmo, parametro, valores, base, progreso=None):
    """Entrena todos los valores con todas las semillas. Devuelve los datos en el formato común (ver guardar)."""
    comprobar(algoritmo, parametro, base)
    tareas = [(algoritmo, parametros(parametro, v, base), s) for v in valores for s in comun.SEMILLAS]
    datos = {}
    procesos = min(len(tareas), multiprocessing.cpu_count())
    with multiprocessing.get_context("spawn").Pool(procesos) as pool:
        for k, r in enumerate(pool.imap(entrenar_y_evaluar, tareas)):
            i, s = divmod(k, len(comun.SEMILLAS))
            datos |= {f"{clave}_{i}_{s}": valor for clave, valor in r.items()}
            if progreso:
                progreso(k + 1, len(tareas))
        if parametro == "final":
            # La tabla Q en la k-ésima solución: con la misma semilla, basta con parar en ese episodio
            metas = np.flatnonzero(datos["recompensa_0_0"] > 0) + 1
            paradas = {n: int(metas[n - 1]) for n in SOLUCIONES if len(metas) >= n}
            tablas = pool.map(entrenar_y_evaluar, [(algoritmo, {**tareas[0][1], "episodios": ep}, comun.SEMILLAS[0])
                                                   for ep in paradas.values()])
            for (n, episodio), r in zip(paradas.items(), tablas):
                if "Q" in r:
                    datos[f"Qsolucion_{n}"], datos[f"episodio_{n}"] = r["Q"], episodio
    datos["info"] = json.dumps({"algoritmo": algoritmo, "parametro": parametro, "valores": list(valores),
                                "base": {**comun.BASE, **base}, "entorno": comun.ENTORNO, "semillas": comun.SEMILLAS})
    return datos


def guardar(datos, carpeta=CARPETA_DATOS):
    """Un .npz con: info (JSON) y, por cada valor i y semilla s, recompensa_i_s, pasos_i_s, epsilon_i_s,
    Q_i_s, eval_recompensa_i_s y eval_pasos_i_s. En "final", además, Qsolucion_n y episodio_n."""
    info = json.loads(datos["info"])
    os.makedirs(carpeta, exist_ok=True)
    archivo = os.path.join(carpeta, f"{info['algoritmo']}_{info['parametro']}.npz")
    np.savez_compressed(archivo, **datos)
    return archivo


def main():
    p = argparse.ArgumentParser(description="Lanzar los experimentos de un algoritmo")
    p.add_argument("nombre", help="archivo de valores/ sin .py (sarsa, qlearning...) o generales")
    p.add_argument("parametros", nargs="*", help="solo estos (por defecto, todos y 'final')")
    args = p.parse_args()
    if args.nombre == "generales":
        for algoritmo, pruebas in comun.GENERALES.items():
            for parametro, valores in pruebas.items():
                print(f"{algoritmo} · {parametro}: {valores}", flush=True)
                print(f"   guardado en {os.path.relpath(guardar(ejecutar(algoritmo, parametro, valores, {})))}")
        return
    try:
        m = importlib.import_module(f"valores.{args.nombre}")
    except ModuleNotFoundError:
        raise SystemExit(f"No existe experimentos/valores/{args.nombre}.py")
    todos = {**m.EXPERIMENTOS, "final": {"valores": ["final"], "base": m.FINAL}}
    elegidos = args.parametros or list(todos)
    malos = [e for e in elegidos if e not in todos]
    if malos:
        raise SystemExit(f"{malos} no está en experimentos/valores/{args.nombre}.py. Hay: {', '.join(todos)}")
    for e in elegidos:
        print(f"{m.ALGORITMO} · {e}: {todos[e]['valores']}", flush=True)
        try:
            archivo = guardar(ejecutar(m.ALGORITMO, e, todos[e]["valores"], todos[e].get("base", {})))
        except ValueError as error:
            raise SystemExit(f"Error en valores/{args.nombre}.py: {error}")
        print(f"   guardado en {os.path.relpath(archivo)}")
    print("\nPara dibujarlo:  python experimentos/graficar.py")


if __name__ == "__main__":
    main()
