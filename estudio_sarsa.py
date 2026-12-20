"""
estudio_sarsa.py — El estudio completo de SARSA en FrozenLake 8x8 (sin resbalar).    Responsable: Mario

    python estudio_sarsa.py

Ajusta un parámetro cada vez: lo barre con los demás fijos, se fija el valor de DECISIONES y se pasa
al siguiente. Después compara políticas y algoritmos. Todo con la semilla 42. Guarda las gráficas y
las tablas (tablas.txt) en estudio_sarsa_8x8/. Los porqués están en estudio_sarsa_8x8/ESTUDIO.md.
"""

import multiprocessing
import os

import experimentos_sarsa as exp          # (antes que numpy: fija OMP_NUM_THREADS)
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

import config
from graficas import FLECHAS

ENTORNO = "frozenlake8x8"
CARPETA = "estudio_sarsa_8x8"
SEMILLA = config.SEMILLA
DECISIONES = [("alpha", 0.1), ("gamma", 0.95), ("eps_decaimiento", 0.995), ("eps_min", 0.01), ("tau", 0.01),
              ("politica", "epsilon_greedy")]


def ejecutar(pool, casos):
    """casos: {clave: (algoritmo, entorno, params, semilla)} → {clave: resultado}"""
    return dict(zip(casos, pool.map(exp.una_ejecucion, [(*c, 100) for c in casos.values()], chunksize=1)))


def escribir(f, titulo, texto):
    print(f"\n## {titulo}\n{texto}", flush=True)
    f.write(f"## {titulo}\n{texto}\n\n")


def figura(por_valor, parametro, titulo, archivo, entorno=ENTORNO):
    fig = plt.figure(figsize=(13, 8))
    exp.dibujar(fig, parametro, por_valor, titulo, entorno)
    fig.savefig(os.path.join(CARPETA, archivo), dpi=120)
    plt.close(fig)


def mapas(tablas, titulo, archivo, vmax=1.0, columnas=2):
    """Un mapa por tabla Q: color = V(s) = max Q(s,a) y flecha = acción greedy (si Q no es todo 0)."""
    mapa = [[c.decode() for c in fila] for fila in gym.make(**exp.ENTORNOS[ENTORNO]["kwargs"]).unwrapped.desc]
    filas = -(-len(tablas) // columnas)
    fig, ejes = plt.subplots(filas, columnas, figsize=(6 * columnas, 5.4 * filas), squeeze=False)
    for ax, (nombre, Q) in zip(ejes.flat, tablas.items()):
        im = ax.imshow(Q.max(axis=1).reshape(8, 8), cmap="viridis", vmin=0, vmax=vmax)
        fig.colorbar(im, ax=ax, label="V(s) = max Q(s, a)")
        for s in range(64):
            f, c = divmod(s, 8)
            if mapa[f][c] in "HG":
                ax.text(c, f, mapa[f][c], ha="center", va="center", fontsize=13, weight="bold",
                        color="red" if mapa[f][c] == "H" else "white")
            elif Q[s].any():
                dx, dy = FLECHAS[int(np.argmax(Q[s]))]
                ax.arrow(c - 0.25 * dx, f - 0.25 * dy, 0.4 * dx, 0.4 * dy, head_width=0.2, color="white",
                         length_includes_head=True)
        ax.set(title=nombre, xticks=[], yticks=[])
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA, archivo), dpi=120)
    plt.close(fig)


def main():
    os.makedirs(CARPETA, exist_ok=True)
    base = exp.base_de(ENTORNO)
    valores = exp.ENTORNOS[ENTORNO]["valores"]
    with multiprocessing.get_context("spawn").Pool() as pool, \
            open(os.path.join(CARPETA, "tablas.txt"), "w") as f:
        f.write(f"SARSA en FrozenLake 8x8 sin resbalar · semilla {SEMILLA}\nBase de partida: {base}\n\n"
                f"{exp.LEYENDA_FROZENLAKE}\n\n")

        # 1-6. Un parámetro cada vez, fijando el elegido antes de pasar al siguiente
        for i, (parametro, elegido) in enumerate(DECISIONES, 1):
            salida = ejecutar(pool, {v: ("sarsa", ENTORNO, exp.params_de_ejecucion(base, parametro, v), SEMILLA)
                                     for v in valores[parametro]})
            por_valor = {v: [r] for v, r in salida.items()}
            fijos = ", ".join(f"{k}={v}" for k, v in base.items() if k != parametro)
            escribir(f, f"{i}. {parametro}", f"Fijos: {fijos}\n{exp.tabla(parametro, por_valor, ENTORNO)}\n"
                                             f"{exp.texto_mejor(parametro, por_valor, ENTORNO)} | ELEGIDO: {elegido}")
            figura(por_valor, parametro, f"SARSA · FrozenLake 8x8 · {parametro}", f"{i}_{parametro}.png")
            if parametro == "gamma":
                mapas({f"gamma = {v}": r["pesos"] for v, r in salida.items()},
                      "Lo que cree valer cada casilla según gamma", "2_gamma_mapas.png")
            if parametro == "alpha":
                # La evaluación es una foto del último episodio: se repite parando en otros momentos
                paradas = range(4000, 5001, 100)
                fotos = ejecutar(pool, {(v, n): ("sarsa", ENTORNO, dict(base, alpha=v, episodios=n), SEMILLA)
                                        for v in valores["alpha"] for n in paradas})
                escribir(f, "1b. alpha: éxito en evaluación parando entre los episodios 4000 y 5000 (cada 100)",
                         "\n".join(f"alpha={v}: " + " ".join(f"{100 * fotos[v, n]['exito']:3.0f}" for n in paradas)
                                   + f"  | paradas con 100 %: {sum(fotos[v, n]['exito'] == 1 for n in paradas)}/11"
                                   for v in valores["alpha"]))
            base[parametro] = elegido

        # 7. Algoritmos, con la misma configuración final, semilla y episodios (Q-Learning: pendiente)
        salida = ejecutar(pool, {a: (a, ENTORNO, base, SEMILLA) for a in ("sarsa", "montecarlo")})
        por_alg = {a: [r] for a, r in salida.items()}
        escribir(f, "7. algoritmos", f"Configuración: {base}\n{exp.tabla('algoritmo', por_alg, ENTORNO)}")
        figura(por_alg, "algoritmo", "SARSA y Monte Carlo · FrozenLake 8x8", "7_algoritmos.png")

        # 8. La tabla Q justo después de la primera meta, y la final
        tablas = {}
        texto = []
        for a, r in salida.items():
            n = r["primera_meta"]
            Q1 = ejecutar(pool, {a: (a, ENTORNO, dict(base, episodios=n), SEMILLA)})[a]["pesos"]
            tablas[f"{a}: tras la primera meta (episodio {n})"] = Q1
            tablas[f"{a}: al final"] = r["pesos"]
            texto.append(f"{a}: tras la primera meta (episodio {n}) hay {np.count_nonzero(Q1)} valores de Q "
                         f"distintos de 0, en {np.count_nonzero(Q1.any(axis=1))} casillas")
        escribir(f, "8. tabla Q tras la primera meta", "\n".join(texto))
        mapas(tablas, "Cómo se reparte el premio: SARSA y Monte Carlo", "8_tablas_q.png")

        # 9. ¿Por qué con tau = 0.1 los pasos vuelven a subir después de aprender? (duda de notas.ipynb)
        fotos = ejecutar(pool, {n: ("sarsa", ENTORNO, dict(base, politica="softmax", tau=0.1, episodios=n), SEMILLA)
                                for n in (2000, 3000, 3500, 4000, 5000)})
        lineas = []
        for n, r in fotos.items():
            q = r["pesos"][0]
            p = np.exp((q - q.max()) / 0.1)
            lineas.append(f"tras {n} ep.: pasos (últ. 10 %) {r['pasos_final']:5.1f} | Q(salida) [izq, abajo, der, "
                          f"arriba] = {np.round(q, 2)} | probabilidad de cada acción = {np.round(p / p.sum(), 2)}")
        escribir(f, "9. softmax con tau = 0.1: la casilla de salida a lo largo del entrenamiento", "\n".join(lineas))

        # 10. Comprobación aparte: ¿dependen las conclusiones de la semilla? Políticas con 8 semillas
        casos = {(p, s): ("sarsa", ENTORNO, dict(base, politica=p), s) for p in valores["politica"] for s in range(8)}
        casos |= {("montecarlo", s): ("montecarlo", ENTORNO, base, s) for s in range(8)}
        salida = ejecutar(pool, casos)
        por = {p: [salida[p, s] for s in range(8)] for p in [*valores["politica"], "montecarlo"]}
        escribir(f, "10. comprobación con 8 semillas (0-7); montecarlo usa epsilon_greedy",
                 exp.tabla("politica", por, ENTORNO))


if __name__ == "__main__":
    main()
