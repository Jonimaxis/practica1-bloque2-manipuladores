"""
resultados.py — Guardar cada ejecución con su configuración, para poder compararlas después.

Cada ejecución de main.py crea una carpeta  resultados/<fecha>_<entorno>_<algoritmo>_<politica>[_<etiqueta>]/
    config.json   qué se ejecutó (entorno, algoritmo, política, semilla, TODOS los parámetros)
                  y el resumen de la evaluación (media, desviación, tasa de éxito). Se lee a mano.
    datos.npz     los datos en bruto: historial del entrenamiento (recompensa, pasos, epsilon,
                  Q si el algoritmo la devuelve) y las recompensas de la evaluación.
    *.png         las gráficas de esa ejecución.

comparar.py usa cargar() para leer varias carpetas y dibujarlas juntas.
"""

import json
import os
from datetime import datetime

import numpy as np


def guardar(carpeta_base, config, historial, evaluacion):
    """Crea la carpeta de la ejecución, guarda config.json y datos.npz y devuelve la ruta."""
    nombre = "_".join(str(p) for p in [datetime.now().strftime("%Y%m%d-%H%M%S"), config["entorno"],
                                       config["algoritmo"], config["politica"], config.get("etiqueta")]
                      if p)
    carpeta = os.path.join(carpeta_base, nombre)
    os.makedirs(carpeta, exist_ok=True)

    with open(os.path.join(carpeta, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    np.savez(os.path.join(carpeta, "datos.npz"), evaluacion=evaluacion,
             **{clave: np.asarray(valor) for clave, valor in historial.items()})
    return carpeta


def cargar(carpeta):
    """Lee una ejecución guardada: devuelve {"carpeta", "config", "historial", "evaluacion"}."""
    with open(os.path.join(carpeta, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    with np.load(os.path.join(carpeta, "datos.npz")) as datos:
        historial = {clave: datos[clave] for clave in datos.files if clave != "evaluacion"}
        evaluacion = datos["evaluacion"]
    return {"carpeta": carpeta, "config": config, "historial": historial, "evaluacion": evaluacion}


def es_ejecucion(carpeta):
    return os.path.isfile(os.path.join(carpeta, "config.json"))


def etiquetas(ejecuciones):
    """Nombre corto para la leyenda de cada ejecución: su etiqueta o, si no tiene, solo los
    valores que CAMBIAN entre las ejecuciones comparadas (p. ej. "algoritmo=sarsa, gamma=0.5")."""
    planas = [{**{k: v for k, v in e["config"].items() if k not in ("params", "evaluacion", "fecha", "mapa")},
               **e["config"]["params"]} for e in ejecuciones]
    claves = sorted({k for p in planas for k in p})
    cambian = [k for k in claves if k != "etiqueta" and len({str(p.get(k)) for p in planas}) > 1]
    nombres = []
    for p in planas:
        if p.get("etiqueta"):
            nombres.append(p["etiqueta"])
        elif cambian:
            nombres.append(", ".join(f"{k}={p.get(k)}" for k in cambian))
        else:
            nombres.append(f"{p['algoritmo']} ({p['politica']})")
    return nombres
