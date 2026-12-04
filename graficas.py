"""
graficas.py — Gráficas comunes para todos los algoritmos (mismo formato → comparables).

Todas reciben el 'historial' que devuelve entrenar() (ver algoritmos/__init__.py).
"""

import os

import matplotlib.pyplot as plt
import numpy as np


def media_movil(valores, ventana=100):
    """Media de los últimos 'ventana' valores en cada punto (suaviza las curvas ruidosas)."""
    valores = np.asarray(valores, dtype=float)
    if len(valores) < ventana:
        return valores
    return np.convolve(valores, np.ones(ventana) / ventana, mode="valid")


def curva_aprendizaje(historial, titulo, archivo=None):
    """Recompensa por episodio (media móvil), longitud de los episodios y ε a lo largo del entrenamiento."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(historial["recompensa"], alpha=0.3, label="por episodio")
    ax[0].plot(media_movil(historial["recompensa"]), label="media móvil (100)")
    ax[0].set(title="Recompensa", xlabel="episodio")
    ax[0].legend()
    ax[1].plot(media_movil(historial["pasos"]))
    ax[1].set(title="Pasos por episodio (media móvil)", xlabel="episodio")
    ax[2].plot(historial["epsilon"])
    ax[2].set(title="ε (o τ)", xlabel="episodio")
    fig.suptitle(titulo)
    fig.tight_layout()
    if archivo:
        os.makedirs(os.path.dirname(archivo), exist_ok=True)
        fig.savefig(archivo, dpi=120)
    return fig


# TODO (equipo): más gráficas para la memoria, por ejemplo:
#   - comparar varios algoritmos/políticas en la misma figura
#   - tasa de éxito, episodios hasta convergencia, estabilidad entre semillas
#   - cómo terminan los episodios (meta/agujero, aterrizaje/choque...)
#   - la tabla Q aprendida (flechas sobre el mapa de FrozenLake, V(s) = max Q)
