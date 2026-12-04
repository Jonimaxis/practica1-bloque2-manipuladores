"""
graficas.py — Gráficas comunes para todos los algoritmos (mismo formato → comparables).

De UNA ejecución (las llama main.py al terminar):
    curva_aprendizaje   recompensa, pasos y ε a lo largo del entrenamiento
    tabla_q             FrozenLake: qué ha aprendido el agente (V(s) = max Q, flechas y tabla Q)

De VARIAS ejecuciones guardadas (las llama comparar.py):
    comparar_curvas       curvas de aprendizaje superpuestas
    comparar_evaluacion   resultado final de cada una (recompensa media y tasa de éxito)
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# Acciones de FrozenLake: 0 izquierda, 1 abajo, 2 derecha, 3 arriba
FLECHAS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
NOMBRES_ACCIONES = ["←", "↓", "→", "↑"]


def media_movil(valores, ventana=100):
    """Media de los últimos 'ventana' valores en cada punto (suaviza las curvas ruidosas).
    Devuelve (x, y) para que la curva quede alineada con el episodio en el que termina la ventana."""
    valores = np.asarray(valores, dtype=float)
    ventana = min(ventana, len(valores))
    y = np.convolve(valores, np.ones(ventana) / ventana, mode="valid")
    return np.arange(ventana - 1, len(valores)), y


def _guardar(fig, archivo):
    fig.tight_layout()
    if archivo:
        os.makedirs(os.path.dirname(archivo) or ".", exist_ok=True)
        fig.savefig(archivo, dpi=120)
    return fig


# ---------------------------------------------------------------------------------------------
# Una ejecución
# ---------------------------------------------------------------------------------------------
def curva_aprendizaje(historial, titulo, archivo=None, ventana=100):
    """Recompensa por episodio (media móvil), longitud de los episodios y ε a lo largo del entrenamiento."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(historial["recompensa"], alpha=0.3, label="por episodio")
    ax[0].plot(*media_movil(historial["recompensa"], ventana), label=f"media móvil ({ventana})")
    ax[0].set(title="Recompensa", xlabel="episodio")
    ax[0].legend()
    ax[1].plot(*media_movil(historial["pasos"], ventana))
    ax[1].set(title=f"Pasos por episodio (media móvil {ventana})", xlabel="episodio")
    ax[2].plot(historial["epsilon"])
    ax[2].set(title="ε (o τ)", xlabel="episodio")
    fig.suptitle(titulo)
    return _guardar(fig, archivo)


def tabla_q(Q, mapa, titulo, archivo=None):
    """FrozenLake. Izquierda: el mapa coloreado con V(s) = max_a Q(s,a) y una flecha con la acción
    greedy de cada casilla (es la política aprendida). Derecha: la tabla Q completa (estado × acción).
    mapa: lista de filas, p. ej. ["SFFF", "FHFH", "FFFH", "HFFG"]."""
    Q = np.asarray(Q)
    filas, columnas = len(mapa), len(mapa[0])
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.2]})

    V = Q.max(axis=1).reshape(filas, columnas)
    im = ax[0].imshow(V, cmap="viridis")
    fig.colorbar(im, ax=ax[0], label="V(s) = max Q(s, a)")
    for s in range(filas * columnas):
        f, c = divmod(s, columnas)
        letra = mapa[f][c]
        if letra in "HG":   # agujero o meta: estado terminal, no hay acción que tomar
            ax[0].text(c, f, letra, ha="center", va="center", fontsize=16, weight="bold",
                       color="red" if letra == "H" else "white")
        elif Q[s].any():    # si la fila es toda 0 el agente nunca aprendió nada ahí
            dx, dy = FLECHAS[int(np.argmax(Q[s]))]
            ax[0].arrow(c - 0.25 * dx, f - 0.25 * dy, 0.4 * dx, 0.4 * dy,
                        head_width=0.15, color="white", length_includes_head=True)
    ax[0].set(title="Política greedy aprendida", xticks=[], yticks=[])

    im = ax[1].imshow(Q, cmap="viridis", aspect="auto")
    fig.colorbar(im, ax=ax[1], label="Q(s, a)")
    for (s, a), valor in np.ndenumerate(Q):
        ax[1].text(a, s, f"{valor:.2f}", ha="center", va="center", fontsize=7, color="w")
    ax[1].set(title="Tabla Q", xlabel="acción", ylabel="estado",
              xticks=range(Q.shape[1]), xticklabels=NOMBRES_ACCIONES[:Q.shape[1]],
              yticks=range(Q.shape[0]))
    fig.suptitle(titulo)
    return _guardar(fig, archivo)


# ---------------------------------------------------------------------------------------------
# Varias ejecuciones (cargadas con resultados.cargar)
# ---------------------------------------------------------------------------------------------
def comparar_curvas(ejecuciones, nombres, archivo=None, ventana=100):
    """Recompensa, pasos y ε (media móvil) de varias ejecuciones en la misma figura."""
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for e, nombre in zip(ejecuciones, nombres):
        h = e["historial"]
        linea, = ax[0].plot(*media_movil(h["recompensa"], ventana), label=nombre)
        ax[1].plot(*media_movil(h["pasos"], ventana), color=linea.get_color())
        ax[2].plot(h["epsilon"], color=linea.get_color())
    ax[0].set(title=f"Recompensa (media móvil {ventana})", xlabel="episodio")
    ax[1].set(title=f"Pasos por episodio (media móvil {ventana})", xlabel="episodio")
    ax[2].set(title="ε (o τ)", xlabel="episodio")
    ax[0].legend(fontsize=8)
    return _guardar(fig, archivo)


def comparar_evaluacion(ejecuciones, nombres, archivo=None):
    """Resultado de la política final (sin explorar) de cada ejecución:
    recompensa media ± desviación y porcentaje de episodios con éxito."""
    medias = [e["evaluacion"].mean() for e in ejecuciones]
    desv = [e["evaluacion"].std() for e in ejecuciones]
    exito = [100 * e["config"]["evaluacion"]["exito"] for e in ejecuciones]
    x = np.arange(len(ejecuciones))

    fig, ax = plt.subplots(1, 2, figsize=(max(10, 1.6 * len(ejecuciones)), 4.5))
    ax[0].bar(x, medias, yerr=desv, capsize=4)
    ax[0].set(title="Recompensa en evaluación (media ± desv.)")
    barras = ax[1].bar(x, exito, color="tab:green")
    ax[1].bar_label(barras, fmt="%.0f%%")
    ax[1].set(title="Episodios con éxito en evaluación", ylim=(0, 105))
    for a in ax:
        a.set_xticks(x, nombres, rotation=20, ha="right", fontsize=8)
    return _guardar(fig, archivo)
