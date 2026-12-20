"""
figuras_memoria.py — Gráficas de SARSA para la memoria (compactas, legibles a ancho de página).    Responsable: Mario

    python figuras_memoria.py CARPETA_DESTINO

Mismos entrenamientos que estudio_sarsa.py (FrozenLake 8x8, semilla 42, mismas DECISIONES).
"""

import multiprocessing
import os
import sys

import experimentos_sarsa as exp
import matplotlib.pyplot as plt
import numpy as np

import estudio_sarsa as est
from graficas import media_movil

SIMBOLO = {"alpha": r"$\alpha$", "gamma": r"$\gamma$", "eps_decaimiento": r"$\delta$",
           "eps_min": r"$\varepsilon_{min}$", "tau": r"$\tau$"}


def texto(v):
    return str(v).replace(".", ",").replace("epsilon_greedy", "ε-greedy").replace("softmax", "Softmax")


def figura(resultados, parametro, archivo, derecha="pasos"):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    for v, r in resultados.items():
        nombre = f"{SIMBOLO[parametro]} = {texto(v)}" if parametro in SIMBOLO else texto(v)
        ax[0].plot(*media_movil(r["curva"], 100), label=nombre, lw=1.3)
        if derecha == "pasos":
            ax[1].plot(*media_movil(r["pasos"], 100), lw=1.3)
        else:
            ax[1].plot(r["exploracion"], lw=1.6)
    ax[0].set(xlabel="Episodio", ylabel="Tasa de éxito (media móvil 100)", ylim=(-0.03, 1.05))
    ax[0].legend(fontsize=8)
    if derecha == "pasos":
        ax[1].axhline(14, color="k", ls="--", lw=1, label="camino más corto (14)")
        ax[1].legend(fontsize=8)
        ax[1].set(xlabel="Episodio", ylabel="Pasos (media móvil 100)")
    else:
        ax[1].set(xlabel="Episodio", ylabel="ε")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(archivo, dpi=200)
    plt.close(fig)


def main():
    destino = sys.argv[1]
    os.makedirs(destino, exist_ok=True)
    base = exp.base_de(est.ENTORNO)
    with multiprocessing.get_context("spawn").Pool() as pool:
        casos = {}
        for parametro, elegido in est.DECISIONES:
            for v in exp.ENTORNOS[est.ENTORNO]["valores"][parametro]:
                casos[parametro, v] = ("sarsa", est.ENTORNO, exp.params_de_ejecucion(base, parametro, v), est.SEMILLA)
            base[parametro] = elegido
        salida = est.ejecutar(pool, casos)
    for parametro, _ in est.DECISIONES:
        res = {v: r for (p, v), r in salida.items() if p == parametro}
        figura(res, parametro, os.path.join(destino, f"sarsa_{parametro}.png"),
               "epsilon" if parametro == "eps_decaimiento" else "pasos")
        if parametro == "gamma":
            # Mapa de V(s) = max Q(s, a) con las flechas de la política aprendida, miope y elegido
            est.CARPETA = destino
            est.mapas({f"γ = {texto(v)}": res[v]["pesos"] for v in (0.5, 0.95)}, "", "sarsa_gamma_mapas.png")


if __name__ == "__main__":
    main()
