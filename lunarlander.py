"""
lunarlander.py — Fase 2: los algoritmos en LunarLander (entorno elegido).

LunarLander tiene observación CONTINUA (8 valores) y 4 acciones discretas:
  - DQN trabaja directamente con la observación continua (red neuronal en lugar de tabla).
  - Monte Carlo, SARSA y Q-Learning son tabulares: solo pueden aplicarse discretizando la
    observación (config.DISCRETIZACIONES), y se estudia cuánto se pierde al hacerlo.

    python lunarlander.py

Usa la caché de resultados/ (lo ya entrenado no se repite). Para entrenar en paralelo antes:
    python experimentos.py lunarlander
Tablas → resultados/lunarlander/tablas/      Figuras → resultados/lunarlander/figuras/
"""

import matplotlib.pyplot as plt
import numpy as np

import config
import graficas as gr
from entorno import CAUSAS, VARIABLES, causa_terminal, crear_entorno
from experimentos import construir_params, ejecutar_experimento, entrenar_final
from algoritmos import evaluar

ENTORNO = "lunarlander"
CAUSAS_LL = CAUSAS[ENTORNO]


def titulo(texto):
    print(f"\n{'=' * 90}\n{texto}\n{'=' * 90}")


def explorar_entorno():
    """Espacios del entorno y política aleatoria como línea base (lo mínimo que hay que superar)."""
    titulo("1. Entorno y política aleatoria")
    env = crear_entorno(ENTORNO)
    print("Observación original:", env.unwrapped.observation_space)
    print("Acciones:", env.action_space, "(0 nada, 1 motor izq., 2 motor principal, 3 motor der.)")
    print("Estados tras discretizar (tabulares):", env.observation_space.n, "=", " × ".join(map(str, env.tamanos)))
    s, _ = env.reset(seed=0)
    print("Ejemplo: observación", np.round(env.obs_continua, 3), "→ estado", s,
          "→ intervalos", dict(zip(VARIABLES + ["pata_izq", "pata_der"], map(int, env.estado_a_indices(s)))))

    rng = np.random.default_rng(0)
    rec, pasos, causas = [], [], []
    for k in range(300):
        env.reset(seed=config.SEMILLA_EVAL + k)
        term = trunc = False
        G, n = 0.0, 0
        while not (term or trunc):
            _, r, term, trunc, _ = env.step(int(rng.integers(4)))
            G, n = G + r, n + 1
        rec.append(G), pasos.append(n), causas.append(causa_terminal(env, term, trunc))
    rec, causas = np.array(rec), np.array(causas)
    print(f"\nPolítica ALEATORIA (300 episodios): recompensa {rec.mean():.1f} ± {rec.std():.1f}, "
          f"pasos medios {np.mean(pasos):.0f}")
    for c, nombre in CAUSAS_LL.items():
        print(f"   {nombre:28s}: {np.mean(causas == c):.0%}")


def comparar_algoritmos_politicas():
    titulo("2. Algoritmos × políticas (tabulares con discretización 'gruesa_3', DQN con observación continua)")
    res = ejecutar_experimento(ENTORNO, "algoritmos_politicas")
    filas = gr.tabla_resumen(res)
    gr.imprimir_tabla(filas, "LunarLander: algoritmos × políticas", "algoritmos_politicas")
    gr.barras_resumen(filas, "LunarLander: algoritmos × políticas", "algoritmos_politicas_barras")
    for alg in config.ALGORITMOS_POR_ENTORNO[ENTORNO]:
        sub = {k.split("|")[1]: v for k, v in res.items() if k.startswith(alg + "|")}
        gr.curvas_aprendizaje(sub, f"{alg}: efecto de la política", f"curvas_{alg}")
    for pol in config.POLITICAS:
        sub = {k.split("|")[0]: v for k, v in res.items() if k.endswith("|" + pol)}
        gr.curvas_aprendizaje(sub, f"{pol}: comparación de algoritmos", f"curvas_{pol}", mostrar_exploracion=False)
        gr.convergencia_valor(sub, f"{pol}: convergencia de la función de valor", f"convergencia_{pol}")
    gr.causas_terminales(res, "Cómo terminan los episodios durante el entrenamiento", "causas_algoritmos_politicas")


def barridos():
    titulo("3. Discretización y parámetros (SARSA tabular + ε-greedy como base)")
    for nombre, bordes in config.DISCRETIZACIONES.items():
        tam = [len(bordes[v]) + 1 for v in VARIABLES] + [2, 2]
        print(f"{nombre:10s}: {np.prod(tam):7d} estados  ({' × '.join(map(str, tam))})")
    for exp in ("discretizacion", "alpha", "gamma", "epsilon", "tau", "q_inicial"):
        res = ejecutar_experimento(ENTORNO, exp)
        filas = gr.tabla_resumen(res)
        gr.imprimir_tabla(filas, f"Barrido: {exp}", f"barrido_{exp}")
        gr.curvas_aprendizaje(res, f"Barrido: {exp}", f"barrido_{exp}_curvas",
                              mostrar_exploracion=exp in ("epsilon", "tau"))
        gr.barras_resumen(filas, f"Barrido: {exp}", f"barrido_{exp}_barras")
        if exp in ("discretizacion", "gamma"):
            gr.convergencia_valor(res, f"Barrido {exp}: convergencia de la función de valor", f"barrido_{exp}_convergencia")
            gr.causas_terminales(res, f"Barrido {exp}: cómo terminan los episodios", f"barrido_{exp}_causas")


def agente_final():
    titulo("4. Agente final")
    params = construir_params(ENTORNO, config.PARAMS_FINAL)
    print("Parámetros finales:", params)
    res = entrenar_final()
    gr.curvas_aprendizaje({"agente final": [res]}, "Agente final", "final_curvas")
    gr.convergencia_valor({"agente final": [res]}, "Agente final: convergencia", "final_convergencia")
    gr.causas_terminales({"agente final": [res]}, "Agente final: estados terminales", "final_causas", ventana=100)
    gr.evolucion_acciones(res, "final_acciones")

    env = crear_entorno(ENTORNO, params)
    politica = res["red"].q if params["algoritmo"] == "dqn" else res["Q"]
    n = config.EVAL_FINAL_EPISODIOS
    ev = evaluar(env, politica, n, config.SEMILLA_EVAL + 50_000, causa_terminal, guardar_trayectorias=5)
    umbral = config.ENTORNOS[ENTORNO]["umbral_exito"]
    print(f"\nEvaluación greedy final ({n} episodios nuevos):")
    print(f"   recompensa media {ev['recompensa'].mean():.1f} ± {ev['recompensa'].std():.1f} "
          f"(mediana {np.median(ev['recompensa']):.1f})")
    print(f"   tasa de éxito (≥{umbral}): {np.mean(ev['recompensa'] >= umbral):.0%}")
    print(f"   pasos medios: {ev['pasos'].mean():.0f}")
    for c, nombre in CAUSAS_LL.items():
        print(f"   {nombre:28s}: {np.mean(ev['causa'] == c):.0%}")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(ev["recompensa"], bins=30)
    ax.axvline(umbral, ls="--", c="k")
    ax.set(title="Agente final: distribución de la recompensa (greedy)", xlabel="recompensa", ylabel="episodios")
    gr.guardar(fig, "final_histograma")

    trays = ev["trayectorias"]
    gr.trayectoria_episodio(max(trays, key=lambda t: t["recompensas"].sum()), "Episodio greedy (mejor de 5)", "final_episodio_mejor")
    gr.trayectoria_episodio(min(trays, key=lambda t: t["recompensas"].sum()), "Episodio greedy (peor de 5)", "final_episodio_peor")
    if params["algoritmo"] != "dqn":
        gr.analisis_tabla_q(res, env, "final_tabla_q")
    env.close()

    if config.MOSTRAR_DEMO:
        env_demo = crear_entorno(ENTORNO, params, render_mode="human")
        evaluar(env_demo, politica, config.DEMO_EPISODIOS, 123, causa_terminal)
        env_demo.close()


if __name__ == "__main__":
    gr.usar_entorno(ENTORNO)
    explorar_entorno()
    comparar_algoritmos_politicas()
    barridos()
    agente_final()
    if config.MOSTRAR_FIGURAS:
        plt.show()
    else:
        plt.close("all")
