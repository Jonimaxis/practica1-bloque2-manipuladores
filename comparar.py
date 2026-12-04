"""
comparar.py — Compara ejecuciones ya guardadas en resultados/ (no entrena nada).

    python comparar.py                                   # todas las de resultados/
    python comparar.py resultados/*frozenlake*           # solo las de FrozenLake
    python comparar.py resultados/*qlearning* resultados/*sarsa*

Imprime una tabla con el resultado de cada una y guarda en resultados/comparativas/<fecha>_*.png
las curvas de aprendizaje superpuestas y el resultado de la evaluación. En las leyendas solo
aparecen los parámetros que cambian entre las ejecuciones comparadas (o su --etiqueta).
"""

import argparse
import os
from datetime import datetime

import matplotlib.pyplot as plt

import config
import graficas
import resultados


def main():
    p = argparse.ArgumentParser(description="Comparar ejecuciones guardadas")
    p.add_argument("carpetas", nargs="*", help="carpetas de resultados (por defecto, todas)")
    args = p.parse_args()

    carpetas = args.carpetas or [os.path.join(config.CARPETA_RESULTADOS, c)
                                 for c in sorted(os.listdir(config.CARPETA_RESULTADOS))]
    ejecuciones = [resultados.cargar(c) for c in carpetas if resultados.es_ejecucion(c)]
    if not ejecuciones:
        raise SystemExit("No hay ejecuciones guardadas que comparar.")
    if len({e["config"]["entorno"] for e in ejecuciones}) > 1:
        print("Aviso: estás mezclando entornos distintos; sus recompensas no son comparables.")

    nombres = resultados.etiquetas(ejecuciones)
    print(f"\n{'ejecución':<45} {'episodios':>9} {'recompensa eval.':>18} {'éxito':>7}")
    for e, nombre in zip(ejecuciones, nombres):
        ev = e["config"]["evaluacion"]
        print(f"{nombre[:45]:<45} {e['config']['params']['episodios']:>9} "
              f"{ev['media']:>9.2f} ± {ev['desviacion']:<6.2f} {100 * ev['exito']:>6.0f}%")

    base = os.path.join(config.CARPETA_RESULTADOS, "comparativas", datetime.now().strftime("%Y%m%d-%H%M%S"))
    graficas.comparar_curvas(ejecuciones, nombres, f"{base}_curvas.png")
    graficas.comparar_evaluacion(ejecuciones, nombres, f"{base}_evaluacion.png")
    print(f"\nGráficas guardadas en {base}_*.png")
    plt.show()


if __name__ == "__main__":
    main()
