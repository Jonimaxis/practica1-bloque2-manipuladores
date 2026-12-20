"""
graficar.py — TODAS las gráficas y tablas de la memoria, con el mismo estilo. No entrena nada.

    python experimentos/graficar.py                      # todo lo que haya en datos/
    python experimentos/graficar.py sarsa                # solo lo de un algoritmo
    python experimentos/graficar.py sarsa_alpha          # solo un experimento

Lee datos/*.npz (los crea lanzar.py) y deja en figuras/:
    <algoritmo>_<parámetro>.png / .tex      un experimento: gráfica y tabla para LaTeX (\\input)
    <algoritmo>_tablas_q.png                la tabla Q tras la 1ª solución, la 10ª y al final
    comparativa_algoritmos.png / .tex       todos los algoritmos con su configuración final
Para cambiar el aspecto de las gráficas de TODOS, basta con cambiar este archivo.
"""

import argparse
import glob
import json
import os

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from lanzar import AQUI, CARPETA_DATOS      # (antes que graficas: añade la carpeta del proyecto a la ruta)
from graficas import FLECHAS, media_movil
from valores import comun

CARPETA_FIGURAS = os.path.join(AQUI, "figuras")
VENTANA = 100                               # media móvil
TAMANO = (9, 3.4)                           # pulgadas: para \includegraphics[width=\textwidth]
PASOS_Y = (10, 60)                          # mismo eje en todas, para que se puedan comparar a ojo
COLORES = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]     # se distinguen con daltonismo
ALGORITMOS = {"montecarlo": "Monte Carlo", "qlearning": "Q-Learning", "sarsa": "SARSA", "dqn": "DQN"}
POLITICAS = {"greedy": "Greedy", "epsilon_greedy": "ε-greedy", "softmax": "Softmax"}
# parámetro: (símbolo en las gráficas, símbolo en LaTeX, nombre)
SIMBOLOS = {
    "alpha": ("α", r"$\alpha$", "la tasa de aprendizaje"),
    "gamma": ("γ", r"$\gamma$", "el factor de descuento"),
    "eps_decaimiento": ("δ", r"$\delta$", r"el decaimiento de $\varepsilon$"),
    "eps_min": ("ε mín.", r"$\varepsilon_{min}$", r"el valor mínimo de $\varepsilon$"),
    "eps_inicial": ("ε inicial", r"$\varepsilon_0$", r"el valor inicial de $\varepsilon$"),
    "tau": ("τ", r"$\tau$", "la temperatura de Softmax"),
    "politica": ("", "Política", "la política"),
    "episodios": ("episodios", "Episodios", "el número de episodios"),
}


# ---------------------------------------------------------------------------------------------
# Datos y métricas
# ---------------------------------------------------------------------------------------------
def leer(archivo):
    with np.load(archivo) as d:
        datos = {k: d[k] for k in d.files}
    datos["info"] = json.loads(str(datos["info"]))
    return datos


def series(datos, clave, i):
    """La serie 'clave' del valor i, una fila por semilla."""
    return [datos[f"{clave}_{i}_{s}"] for s in range(len(datos["info"]["semillas"]))]


def convergencia(recompensa):
    """Episodio en que la tasa de éxito (media móvil) ha hecho el 90 % de su mejora total. None si no mejora."""
    x, y = media_movil(recompensa, VENTANA)
    final = np.mean(recompensa[-max(1, len(recompensa) // 10):])
    if final - y[0] < 0.05:                 # menos de 5 puntos no es aprender, es ruido
        return None
    return int(x[np.argmax(y >= y[0] + 0.9 * (final - y[0]))])


def metricas(datos, i):
    """Las métricas de la memoria para el valor i (media de las semillas). Iguales para todos."""
    n = []
    for r, p, er, ep in zip(*(series(datos, k, i) for k in ("recompensa", "pasos", "eval_recompensa", "eval_pasos"))):
        fin = max(1, len(r) // 10)
        metas = np.flatnonzero(r > 0)
        n.append({"primera": int(metas[0]) + 1 if len(metas) else None, "convergencia": convergencia(r),
                  "exito_final": r[-fin:].mean(), "pasos_final": p[-fin:].mean(),
                  "exito_eval": er.mean(), "pasos_eval": ep.mean() if er.any() else None})
    return {k: (np.mean([m[k] for m in n if m[k] is not None]) if any(m[k] is not None for m in n) else None)
            for k in n[0]}


COLUMNAS = [("Primera meta", "primera", "{:.0f}"), ("Convergencia", "convergencia", "{:.0f}"),
            ("Éxito final", "exito_final", "{:.0%}"), ("Pasos finales", "pasos_final", "{:.1f}"),
            ("Éxito eval.", "exito_eval", "{:.0%}"), ("Pasos eval.", "pasos_eval", "{:.1f}")]


# ---------------------------------------------------------------------------------------------
# Textos
# ---------------------------------------------------------------------------------------------
def coma(texto):
    return str(texto).replace(".", ",")


def nombre_valor(parametro, v):
    if parametro == "politica":
        return POLITICAS.get(v, v)
    return f"{SIMBOLOS[parametro][0]} = {coma(f'{v:g}')}"


def celdas(m):
    return ["--" if m[clave] is None else coma(formato.format(m[clave])) for _, clave, formato in COLUMNAS]


def tabla_texto(primera_columna, filas):
    todo = [[primera_columna] + [c[0] for c in COLUMNAS]] + [[n, *celdas(m)] for n, m in filas]
    anchos = [max(len(f[i]) for f in todo) for i in range(len(todo[0]))]
    return "\n".join(" | ".join(c.rjust(a) for c, a in zip(f, anchos)) for f in todo)


def tabla_latex(primera_columna, filas, titulo, etiqueta):
    cuerpo = "\n".join("        " + " & ".join([n, *celdas(m)]).replace("%", r"\,\%").replace("ε", r"$\varepsilon$")
                       + r" \\" for n, m in filas)
    cabecera = " & ".join([primera_columna] + [c[0] for c in COLUMNAS])
    return rf"""% Generada por graficar.py: no editar a mano
\begin{{table}}[H]
    \centering
    \footnotesize
    \setlength{{\tabcolsep}}{{4pt}}
    \caption{{{titulo}}}
    \label{{tab:{etiqueta}}}
    \begin{{tabular}}{{l{'c' * len(COLUMNAS)}}}
        \toprule
        {cabecera} \\
        \midrule
{cuerpo}
        \bottomrule
    \end{{tabular}}
\end{{table}}
"""


# ---------------------------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------------------------
def dibujar_curvas(fig, lineas, derecha="pasos"):
    """Izquierda: tasa de éxito. Derecha: pasos (o ε, si lo que se prueba es ε).
    lineas: [(nombre, datos, i)]"""
    fig.clear()
    ejes = fig.subplots(1, 2)
    for color, (nombre, datos, i) in zip(COLORES, lineas):
        for ax, clave in zip(ejes, ("recompensa", derecha)):
            filas = series(datos, clave, i)
            if clave == "epsilon":
                x, y = np.arange(len(filas[0])), np.array(filas)
            else:
                x = media_movil(filas[0], VENTANA)[0]
                y = np.array([media_movil(f, VENTANA)[1] for f in filas])
            ax.plot(x, y.mean(0), lw=1.3, color=color, label=nombre)
            if len(filas) > 1:
                ax.fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=color, alpha=0.2, lw=0)
    ejes[0].set(ylabel=f"Tasa de éxito (media móvil {VENTANA})", ylim=(-0.03, 1.05))
    if derecha == "pasos":
        ejes[1].axhline(comun.PASOS_OPTIMOS, color="k", ls="--", lw=1)
        ejes[1].set(ylabel=f"Pasos (media móvil {VENTANA})", ylim=PASOS_Y)
    else:
        ejes[1].set(ylabel="ε", ylim=(-0.03, 1.05))
    for ax in ejes:
        ax.set_xlabel("Episodio")
        ax.grid(alpha=0.3)
    ejes[0].legend(fontsize=8)
    fig.tight_layout()


def dibujar_experimento(fig, datos):
    info = datos["info"]
    lineas = [(nombre_valor(info["parametro"], v), datos, i) for i, v in enumerate(info["valores"])]
    dibujar_curvas(fig, lineas, "epsilon" if info["parametro"].startswith("eps_") else "pasos")


def dibujar_tablas_q(fig, tablas):
    """Un mapa por tabla: color = max Q(s,a) y flecha = mejor acción. tablas: [(título, Q)]"""
    fig.clear()
    desc = gym.make(**comun.ENTORNO).unwrapped.desc
    ejes = fig.subplots(1, len(tablas), squeeze=False, gridspec_kw={"wspace": 0.06})[0]
    for ax, (titulo, Q) in zip(ejes, tablas):
        im = ax.imshow(Q.max(axis=1).reshape(desc.shape), cmap="viridis", vmin=0, vmax=1)
        for s, letra in enumerate(c.decode() for c in desc.ravel()):
            f, c = divmod(s, desc.shape[1])
            if letra in "HG":
                ax.text(c, f, letra, ha="center", va="center", fontsize=9, weight="bold",
                        color="red" if letra == "H" else "white")
            elif Q[s].any():
                dx, dy = FLECHAS[int(np.argmax(Q[s]))]
                ax.arrow(c - 0.25 * dx, f - 0.25 * dy, 0.4 * dx, 0.4 * dy, head_width=0.22, color="white",
                         length_includes_head=True)
        ax.set(xticks=[], yticks=[])
        ax.set_title(titulo, fontsize=10)
    fig.colorbar(im, ax=list(ejes), label="max Q(s, a)", shrink=0.85, pad=0.02)


def guardar_figura(nombre, dibujar, *args, tamano=TAMANO):
    fig = plt.figure(figsize=tamano)
    dibujar(fig, *args)
    fig.savefig(os.path.join(CARPETA_FIGURAS, nombre + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def guardar_tabla(nombre, primera, filas, titulo, primera_texto=None):
    print(f"\n{nombre}\n{tabla_texto(primera_texto or primera, filas)}")
    with open(os.path.join(CARPETA_FIGURAS, nombre + ".tex"), "w", encoding="utf-8") as f:
        f.write(tabla_latex(primera, filas, titulo, nombre))


# ---------------------------------------------------------------------------------------------
def avisar_si_no_comparables(todos):
    """Todos los datos tienen que venir de las mismas condiciones que hay ahora en comun.py."""
    for nombre, d in todos.items():
        i = d["info"]
        motivos = [t for t, mal in (("entorno", i["entorno"] != comun.ENTORNO),
                                    ("semillas", i["semillas"] != comun.SEMILLAS),
                                    ("episodios", i["parametro"] != "episodios"
                                     and i["base"]["episodios"] != comun.BASE["episodios"])) if mal]
        if motivos:
            print(f"AVISO: {nombre} se entrenó con otro {', '.join(motivos)} que valores/comun.py: "
                  f"no es comparable con el resto. Vuelve a lanzarlo.")


def main():
    p = argparse.ArgumentParser(description="Gráficas y tablas de la memoria")
    p.add_argument("nombres", nargs="*", help="algoritmo (sarsa) o experimento (sarsa_alpha); por defecto, todo")
    args = p.parse_args()
    todos = {os.path.splitext(os.path.basename(a))[0]: leer(a)
             for a in sorted(glob.glob(os.path.join(CARPETA_DATOS, "*.npz")))}
    elegidos = {n: d for n, d in todos.items()
                if not args.nombres or n in args.nombres or d["info"]["algoritmo"] in args.nombres}
    if not elegidos:
        raise SystemExit(f"No hay datos. Lanza antes algo (python experimentos/lanzar.py sarsa). Hay: {', '.join(todos) or 'nada'}")
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    avisar_si_no_comparables(elegidos)

    for nombre, d in elegidos.items():
        info = d["info"]
        algoritmo = ALGORITMOS.get(info["algoritmo"], info["algoritmo"])
        if info["parametro"] != "final":
            guardar_figura(nombre, dibujar_experimento, d)
            simbolo, latex, largo = SIMBOLOS[info["parametro"]]
            filas = [(nombre_valor(info["parametro"], v).split(" = ")[-1], metricas(d, i))
                     for i, v in enumerate(info["valores"])]
            guardar_tabla(nombre, latex, filas, f"Resultados de {algoritmo} según {largo}.", simbolo or "Política")
        elif "Q_0_0" in d:
            tablas = [(f"{n}ª solución (episodio {int(d[f'episodio_{n}'])})", d[f"Qsolucion_{n}"])
                      for n in (1, 10) if f"Qsolucion_{n}" in d]
            guardar_figura(f"{info['algoritmo']}_tablas_q", dibujar_tablas_q,
                           [*tablas, ("Al terminar", d["Q_0_0"])], tamano=(10, 3.2))

    finales = [(ALGORITMOS.get(d["info"]["algoritmo"], d["info"]["algoritmo"]), d, 0)
               for d in todos.values() if d["info"]["parametro"] == "final"]
    if len(finales) > 1 and not args.nombres:
        guardar_figura("comparativa_algoritmos", dibujar_curvas, finales)
        guardar_tabla("comparativa_algoritmos", "Algoritmo", [(n, metricas(d, i)) for n, d, i in finales],
                      "Comparativa de los algoritmos con su configuración final.")
        bases = {n: {k: v for k, v in d["info"]["base"].items() if v != comun.BASE[k]} for n, d, _ in finales}
        print("Configuración final de cada uno (lo que cambia de comun.BASE):")
        for n, cambios in bases.items():
            print(f"  {n}: {cambios or 'nada'}")
    print(f"\nGráficas (.png) y tablas (.tex) en {os.path.relpath(CARPETA_FIGURAS)}/")


if __name__ == "__main__":
    main()
