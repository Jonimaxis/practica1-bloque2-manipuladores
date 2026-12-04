"""
frozenlake.py — Fase 1: los 4 algoritmos (Monte Carlo, SARSA, Q-Learning, DQN) en FrozenLake 4x4.

Primero en la versión determinista (is_slippery=False), donde se conoce la solución óptima
(6 pasos) y todo converge en segundos, y después en la resbaladiza (no determinista).

    python frozenlake.py

Tablas → resultados/<entorno>/tablas/      Figuras → resultados/<entorno>/figuras/
"""

import matplotlib.pyplot as plt

import config
import graficas as gr
from entorno import crear_entorno
from experimentos import ejecutar_experimento


def analizar_algoritmos_politicas(entorno, titulo):
    gr.usar_entorno(entorno)
    print(f"\n{'=' * 90}\n{titulo}\n{'=' * 90}")
    res = ejecutar_experimento(entorno, "algoritmos_politicas")
    filas = gr.tabla_resumen(res)
    gr.imprimir_tabla(filas, f"{titulo}: algoritmos × políticas", "algoritmos_politicas")
    gr.barras_resumen(filas, f"{titulo}: algoritmos × políticas", "algoritmos_politicas_barras")

    # Curvas por algoritmo (efecto de la política) y por política (comparación de algoritmos)
    for alg in config.ALGORITMOS_POR_ENTORNO[entorno]:
        sub = {k.split("|")[1]: v for k, v in res.items() if k.startswith(alg + "|")}
        gr.curvas_aprendizaje(sub, f"{titulo} — {alg}: efecto de la política", f"curvas_{alg}")
    for pol in config.POLITICAS:
        sub = {k.split("|")[0]: v for k, v in res.items() if k.endswith("|" + pol)}
        gr.curvas_aprendizaje(sub, f"{titulo} — {pol}: algoritmos", f"curvas_{pol}", mostrar_exploracion=False)
        gr.convergencia_valor(sub, f"{titulo} — {pol}: convergencia de la función de valor", f"convergencia_{pol}")
    gr.causas_terminales(res, f"{titulo}: cómo terminan los episodios", "causas", ventana=config.ENTORNOS[entorno]["ventana"])

    # Política aprendida por cada algoritmo (ε-greedy, primera semilla)
    desc = crear_entorno(entorno).unwrapped.desc
    por_alg = {alg: res[f"{alg}|epsilon_greedy"][0] for alg in config.ALGORITMOS_POR_ENTORNO[entorno]}
    for alg, r in por_alg.items():
        print(f"\nPolítica aprendida por {alg} (ε-greedy):")
        print(gr.politica_en_texto(gr.tabla_q_de(r, desc.size), desc))
    gr.mapas_politica_frozenlake(por_alg, desc, f"{titulo}: política y V(s) aprendidas (ε-greedy)", "mapas_politica")
    return res


def analizar_barrido(entorno, titulo, nombre_exp):
    """Cualquier otro experimento de config.EXPERIMENTOS[entorno] (barridos de α, γ, ε, τ...)."""
    gr.usar_entorno(entorno)
    res = ejecutar_experimento(entorno, nombre_exp)
    t = f"{titulo}: {nombre_exp}"
    gr.imprimir_tabla(gr.tabla_resumen(res), t, f"barrido_{nombre_exp}")
    gr.curvas_aprendizaje(res, t, f"barrido_{nombre_exp}_curvas")
    gr.convergencia_valor(res, f"{t} — convergencia de la función de valor", f"barrido_{nombre_exp}_convergencia")
    desc = crear_entorno(entorno).unwrapped.desc
    gr.mapas_politica_frozenlake({k: v[0] for k, v in res.items()}, desc,
                                 f"{t} — política y V(s) aprendidas (1ª semilla)", f"barrido_{nombre_exp}_mapas")


if __name__ == "__main__":
    for entorno, titulo in (("frozenlake", "FrozenLake 4x4 determinista"),
                            ("frozenlake_resbaladizo", "FrozenLake 4x4 resbaladizo")):
        analizar_algoritmos_politicas(entorno, titulo)
        for nombre_exp in config.EXPERIMENTOS[entorno]:
            if nombre_exp != "algoritmos_politicas":
                analizar_barrido(entorno, titulo, nombre_exp)

    if config.MOSTRAR_FIGURAS:
        plt.show()
    else:
        plt.close("all")
