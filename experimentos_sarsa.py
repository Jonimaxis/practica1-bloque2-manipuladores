"""
experimentos_sarsa.py — Barridos de parámetros de SARSA.    Responsable: Mario

Toma una BASE de parámetros y cambia UN SOLO parámetro cada vez para ver su efecto aislado. En
FrozenLake se usa una sola semilla (42, la de config.py); en LunarLander, varias. Entornos:
    frozenlake8x8            FrozenLake 8x8 normal (determinista), el principal
    frozenlake               FrozenLake 4x4 normal (determinista), el de config.py
    frozenlake_resbaladizo   FrozenLake 4x4 resbaladizo
    lunarlander              LunarLander (solo con sarsa_lineal: el estado es continuo)
Algoritmos: sarsa (tabla, algoritmos/sarsa.py) y sarsa_lineal (aproximación lineal, sarsa_lineal.py).

Con ventana (recomendado):   python interfaz_sarsa.py
Desde la terminal:
    python experimentos_sarsa.py --parametro alpha                   # FrozenLake 8x8, semilla 42
    python experimentos_sarsa.py --entorno lunarlander --parametro alpha
    python experimentos_sarsa.py --parametro alpha --valores 0.05 0.1 0.2 --semillas 5
    python experimentos_sarsa.py --parametro gamma --base alpha=0.2  # cambia la base sin tocar config.py

Imprime una tabla y guarda una gráfica en resultados/experimentos_sarsa/.
"""

import argparse
import importlib
import json
import multiprocessing
import os
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "1")    # un núcleo por entrenamiento (van en paralelo)

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

import config
from graficas import media_movil

# ---------------------------------------------------------------------------------------------
# Entornos: cómo se crean, su base de parámetros y los valores de partida de cada barrido
# ---------------------------------------------------------------------------------------------
_FROZENLAKE_VALORES = {
    "politica":        ["greedy", "epsilon_greedy", "softmax"],
    "alpha":           [0.05, 0.1, 0.2, 0.3],
    "gamma":           [0.9, 0.95, 0.99],
    "eps_min":         [0.01, 0.05, 0.1],
    "eps_decaimiento": [0.995, 0.999, 0.9995],
    "tau":             [0.01, 0.02, 0.05, 0.1],   # τ va en la escala de Q, que en FrozenLake es < 1
}

# En el 8x8 los valores van más separados, para que se note el efecto de cada parámetro
_FROZENLAKE8_VALORES = {
    "alpha":           [0.05, 0.1, 0.3, 0.5, 1.0],
    "gamma":           [0.5, 0.8, 0.95, 0.99],
    "eps_decaimiento": [0.995, 0.999, 0.9995],
    "eps_min":         [0.01, 0.05, 0.1],
    "tau":             [0.01, 0.05, 0.1, 0.5, 1.0],
    "politica":        ["greedy", "epsilon_greedy", "softmax"],
}

# Opcionales de cada entorno: "orden" (de los barridos), "semillas" y "primera_semilla" (por defecto),
# "pasos_optimos" (longitud del camino más corto, para dibujarla como referencia)
ENTORNOS = {
    "frozenlake8x8": {
        "nombre": "FrozenLake 8x8",
        "kwargs": dict(id=config.ENTORNOS["frozenlake"]["id"], map_name="8x8", is_slippery=False),
        "umbral_exito": config.UMBRAL_EXITO["frozenlake"],
        "algoritmos": ["sarsa", "sarsa_lineal"],
        # Mapa 4 veces mayor que el 4x4: con 500 episodios casi nunca se llega a pisar la meta
        "base": dict(config.PARAMS, episodios=5000),
        "valores": _FROZENLAKE8_VALORES,
        # La política al final: se comparan las tres con sus parámetros ya ajustados
        "orden": ["alpha", "gamma", "eps_decaimiento", "eps_min", "tau", "politica"],
        "semillas": 1, "primera_semilla": config.SEMILLA, "pasos_optimos": 14,
    },
    "frozenlake": {
        "nombre": "FrozenLake 4x4",
        "kwargs": dict(id=config.ENTORNOS["frozenlake"]["id"], map_name=config.ENTORNOS["frozenlake"]["map_name"],
                       is_slippery=False),
        "umbral_exito": config.UMBRAL_EXITO["frozenlake"],
        "algoritmos": ["sarsa", "sarsa_lineal"],
        "base": dict(config.PARAMS),                 # la de config.py
        "valores": _FROZENLAKE_VALORES,
        "semillas": 1, "primera_semilla": config.SEMILLA, "pasos_optimos": 6,
    },
    "frozenlake_resbaladizo": {
        "nombre": "FrozenLake resbaladizo",
        "kwargs": dict(id=config.ENTORNOS["frozenlake"]["id"], map_name=config.ENTORNOS["frozenlake"]["map_name"],
                       is_slippery=True),
        "umbral_exito": config.UMBRAL_EXITO["frozenlake"],
        "algoritmos": ["sarsa", "sarsa_lineal"],
        "base": dict(config.PARAMS, episodios=20_000),   # mucho más difícil: necesita más episodios
        "valores": _FROZENLAKE_VALORES,
    },
    "lunarlander": {
        "nombre": "LunarLander",
        "kwargs": dict(id=config.ENTORNOS["lunarlander"]["id"]),
        "umbral_exito": config.UMBRAL_EXITO["lunarlander"],
        "algoritmos": ["sarsa_lineal"],              # la tabla no puede con estados continuos
        # Configuración final del ajuste: con 8 semillas nuevas,
        # 212 ± 27 en evaluación y ninguna semilla por debajo de 174. α y γ interaccionan: γ = 0.999
        # solo funciona con α = 0.01 (con α = 0.005 se hunde).
        "base": dict(episodios=3000, alpha=0.01, gamma=0.999, eps_inicial=1.0, eps_min=0.01,
                     eps_decaimiento=0.99, tau=1.0, orden_fourier=3, acoplamiento=2),
        "valores": {
            "politica":        ["greedy", "epsilon_greedy", "softmax"],
            "alpha":           [0.005, 0.0075, 0.01, 0.015],
            "gamma":           [0.99, 0.995, 0.998, 0.999],
            "eps_min":         [0.01, 0.05, 0.1],
            "eps_decaimiento": [0.98, 0.99, 0.995],
            "tau":             [0.5, 1, 2, 5],       # aquí Q vale decenas: τ mucho mayor que en FrozenLake
            "orden_fourier":   [2, 3, 4],
            "alpha_decaimiento": [1.0, 0.9995, 0.999],   # 1 = α fijo; 0.999: α se divide por ~20 en 3000 ep.
        },
    },
}

# Del parámetro que más cambia el resultado al ajuste fino
ORDEN_RECOMENDADO = ["politica", "alpha", "gamma", "eps_min", "eps_decaimiento", "tau", "orden_fourier",
                     "alpha_decaimiento"]
SOLO_LINEAL = ["orden_fourier", "alpha_decaimiento"]     # parámetros que solo usa sarsa_lineal


def parametros_de(entorno, algoritmo):
    """Parámetros que tiene sentido barrer, en el orden recomendado."""
    valores = ENTORNOS[entorno]["valores"]
    orden = ENTORNOS[entorno].get("orden", ORDEN_RECOMENDADO)
    return [p for p in orden if p in valores and (p not in SOLO_LINEAL or algoritmo == "sarsa_lineal")]


def semillas_de(entorno):
    """(número de semillas, primera semilla) por defecto del entorno."""
    return ENTORNOS[entorno].get("semillas", 3), ENTORNOS[entorno].get("primera_semilla", 0)


def base_de(entorno, politica=None):
    base = dict(ENTORNOS[entorno]["base"])
    base["politica"] = politica or config.POLITICA
    return base


# ---------------------------------------------------------------------------------------------
# Una ejecución
# ---------------------------------------------------------------------------------------------
def convertir(valor):
    """'0.1' -> 0.1; '3' -> 3; 'softmax' -> 'softmax'."""
    try:
        numero = float(valor)
        return int(numero) if numero.is_integer() and "." not in str(valor) else numero
    except ValueError:
        return valor


def episodio_convergencia(recompensas, ventana=100):
    """Primer episodio en que la media móvil recorre el 90 % del camino entre su nivel inicial
    (primera ventana) y su nivel final (último 10 % del entrenamiento). None si no mejora."""
    x, y = media_movil(recompensas, ventana)
    inicio, final = y[0], np.mean(recompensas[-max(1, len(recompensas) // 10):])
    if final - inicio <= 1e-6:
        return None
    return int(x[np.argmax(y >= inicio + 0.9 * (final - inicio))])


def primera_meta(recompensas):
    """Primer episodio (contando desde 1) que consigue recompensa, es decir, que llega a la meta."""
    con_premio = np.flatnonzero(recompensas > 0)
    return int(con_premio[0]) + 1 if len(con_premio) else None


def evaluar(env, politica, n_episodios, rng):
    """Como evaluar() de main.py, pero devuelve también los pasos: (recompensas, pasos)."""
    recompensas, pasos = [], []
    for _ in range(n_episodios):
        estado, _ = env.reset(seed=int(rng.integers(1_000_000)))
        terminado = truncado = False
        total, n = 0.0, 0
        while not (terminado or truncado):
            estado, r, terminado, truncado, _ = env.step(politica(estado))
            total += r
            n += 1
        recompensas.append(total)
        pasos.append(n)
    return np.array(recompensas), np.array(pasos)


def una_ejecucion(tarea):
    """Entrena y evalúa un algoritmo con unos parámetros y una semilla. Se ejecuta en paralelo."""
    algoritmo, entorno, params, semilla, n_eval = tarea
    cfg = ENTORNOS[entorno]
    rng = np.random.default_rng(semilla)
    env = gym.make(**cfg["kwargs"])
    politica, historial = importlib.import_module(f"algoritmos.{algoritmo}").entrenar(env, params, rng)
    recompensas_eval, pasos_eval = evaluar(env, politica, n_eval, rng)
    env.close()
    rec = np.array(historial["recompensa"])
    pasos = np.array(historial["pasos"])
    return {
        "curva": rec,
        "pasos": pasos,
        "exploracion": np.array(historial["epsilon"]),       # ε (o τ con softmax) de cada episodio
        "pasos_eval": float(pasos_eval.mean()),
        "pasos_final": float(pasos[-len(rec) // 10:].mean()),
        "rec_media": float(rec.mean()),                      # de TODO el entrenamiento: premia aprender pronto
        "primera_meta": primera_meta(rec),
        # Cuánto oscila la media móvil al final del entrenamiento (último 20 %): 0 = totalmente estable
        "oscilacion": float(media_movil(rec, 100)[1][-max(1, len(rec) // 5):].std()),
        "exito": float(np.mean(recompensas_eval >= cfg["umbral_exito"])),
        "eval_media": float(recompensas_eval.mean()),
        "rec_final": float(rec[-len(rec) // 10:].mean()),
        "convergencia": episodio_convergencia(rec),
        "delta_q_final": float(np.mean(historial["delta_q"][-len(rec) // 10:])) if "delta_q" in historial else None,
        # Lo que el agente cree que vale la casilla de salida (solo FrozenLake, que tiene tabla Q)
        "v_inicio": float(historial["Q"][0].max()) if "Q" in historial else None,
        # Lo aprendido, para poder ver jugar al agente después (ver_agente_sarsa.py)
        "pesos": historial["W"] if "W" in historial else historial["Q"],
    }


# ---------------------------------------------------------------------------------------------
# Un barrido: un parámetro, varios valores, varias semillas
# ---------------------------------------------------------------------------------------------
def avisos(base, parametro, valores, algoritmo, entorno):
    """Avisos sobre la configuración, p. ej. si ε no llega a eps_min dentro del entrenamiento."""
    mensajes = []
    if algoritmo not in ENTORNOS[entorno]["algoritmos"]:
        mensajes.append(f"ERROR: {algoritmo} no funciona en {ENTORNOS[entorno]['nombre']} "
                        f"(usa {', '.join(ENTORNOS[entorno]['algoritmos'])}).")
    if parametro in ("eps_min", "eps_decaimiento") and base["politica"] != "epsilon_greedy":
        mensajes.append(f"AVISO: la política de la base es {base['politica']}, que no usa epsilon: "
                        f"cambiar {parametro} no tendrá ningún efecto.")
    if base["politica"] == "epsilon_greedy" or parametro == "politica":
        for v in (valores if parametro in ("eps_min", "eps_decaimiento", "episodios") else [None]):
            p = dict(base, **({parametro: v} if v is not None else {}))
            ep_min = np.log(p["eps_min"] / p["eps_inicial"]) / np.log(p["eps_decaimiento"])
            if ep_min > p["episodios"]:
                mensajes.append(f"AVISO: con eps_decaimiento={p['eps_decaimiento']} epsilon llega a "
                                f"eps_min={p['eps_min']} en el episodio {ep_min:.0f}, después de los "
                                f"{p['episodios']} de entrenamiento: eps_min no llega a influir.")
    return mensajes


def barrido(parametro, valores, base, semillas, algoritmo, entorno, n_eval, progreso=None, primera_semilla=0):
    """Entrena con base[parametro] = cada valor, con 'semillas' semillas (0, 1, 2...).
    Devuelve {valor: [resultado de cada semilla]}. progreso(hechas, total) se llama tras cada una."""
    base = dict(base)
    if parametro == "tau":
        base["politica"] = "softmax"        # τ solo tiene sentido con softmax
    tareas = [(algoritmo, entorno, dict(base, **{parametro: v}), s, n_eval)
              for v in valores for s in range(primera_semilla, primera_semilla + semillas)]
    salidas = []
    # "spawn": procesos nuevos y limpios (seguro también cuando se lanza desde la ventana)
    with multiprocessing.get_context("spawn").Pool() as pool:
        for salida in pool.imap(una_ejecucion, tareas):
            salidas.append(salida)
            if progreso:
                progreso(len(salidas), len(tareas))
    return {v: salidas[i * semillas:(i + 1) * semillas] for i, v in enumerate(valores)}


def mejor_valor(por_valor, entorno="lunarlander"):
    """LunarLander: el de más recompensa media en evaluación (en FrozenLake es lo mismo que la tasa de éxito;
    en LunarLander dice más que el % de aterrizajes). En empate, el de más recompensa entrenando.
    FrozenLake: el de más éxito; si empatan (lo normal), el de camino más corto; y si también empatan,
    el de más recompensa media en todo el entrenamiento, es decir, el que aprende antes."""
    if entorno != "lunarlander":
        return max(por_valor, key=lambda v: (np.mean([r["exito"] for r in por_valor[v]]),
                                             -np.mean([r["pasos_eval"] for r in por_valor[v]]),
                                             np.mean([r["rec_media"] for r in por_valor[v]])))
    return max(por_valor, key=lambda v: (np.mean([r["eval_media"] for r in por_valor[v]]),
                                         np.mean([r["rec_final"] for r in por_valor[v]])))


def empatados(por_valor, entorno, margen=0.03):
    """FrozenLake: valores prácticamente iguales al mejor (mismo éxito, mismos pasos y recompensa media
    a menos de 'margen'). Entre ellos, elegir uno u otro no se puede justificar solo con la tabla."""
    if entorno == "lunarlander":
        return []
    def m(v, clave):
        return np.mean([r[clave] for r in por_valor[v]])
    mejor = mejor_valor(por_valor, entorno)
    return [v for v in por_valor if v != mejor and m(v, "exito") == m(mejor, "exito")
            and abs(m(v, "pasos_eval") - m(mejor, "pasos_eval")) < 0.5
            and abs(m(v, "rec_media") - m(mejor, "rec_media")) <= margen]


def texto_mejor(parametro, por_valor, entorno):
    texto = f"Mejor valor de {parametro}: {mejor_valor(por_valor, entorno)}"
    iguales = empatados(por_valor, entorno)
    if iguales:
        texto += f" (casi empatado con {', '.join(str(v) for v in iguales)})"
    return texto


def _celda(valores, formato):
    """Media de las semillas (y ± desviación si hay más de una). Los None no cuentan, pero se indican."""
    validos = [v for v in valores if v is not None]
    if not validos:
        return "nunca"
    texto = format(np.mean(validos), formato)
    if len(valores) > 1:
        texto += f" ± {format(np.std(validos), formato)}"
    if len(validos) < len(valores):
        texto += f" ({len(valores) - len(validos)} no)"
    return texto


def tabla_frozenlake(parametro, por_valor):
    """Como casi todo acaba en 100 % de éxito, las columnas miran la rapidez, los pasos y la estabilidad."""
    columnas = [("éxito eval", "exito", ".0%"), ("pasos eval", "pasos_eval", ".1f"),
                ("1ª meta (ep.)", "primera_meta", ".0f"), ("convergencia (ep.)", "convergencia", ".0f"),
                ("rec. media", "rec_media", ".2f"), ("rec. final", "rec_final", ".2f"),
                ("pasos final", "pasos_final", ".1f"), ("oscilación", "oscilacion", ".3f"),
                ("V(inicio)", "v_inicio", ".4f")]
    filas = [[parametro] + [c[0] for c in columnas]]
    for v, res in por_valor.items():
        filas.append([str(v)] + [_celda([r[clave] for r in res], formato) for _, clave, formato in columnas])
    anchos = [max(len(f[i]) for f in filas) for i in range(len(filas[0]))]
    lineas = [" | ".join(c.rjust(a) for c, a in zip(f, anchos)) for f in filas]
    lineas.insert(1, "-" * len(lineas[0]))
    return "\n".join(lineas)


def leyenda(entorno):
    return LEYENDA_TABLA if entorno == "lunarlander" else LEYENDA_FROZENLAKE


LEYENDA_FROZENLAKE = (
    "éxito eval / pasos eval: jugando sin explorar, al terminar de entrenar\n"
    "1ª meta: primer episodio que llega a la meta (hasta entonces no hay recompensa de la que aprender)\n"
    "convergencia: episodio en que la curva ha hecho el 90 % de su mejora (respecto a su propio nivel final)\n"
    "rec. media: fracción de episodios con éxito en todo el entrenamiento (alta = aprende pronto)\n"
    "rec. final / pasos final: último 10 % del entrenamiento, todavía explorando\n"
    "oscilación: cuánto sube y baja la curva al final (0 = estable) · V(inicio): max Q en la salida")


def tabla(parametro, por_valor, entorno="lunarlander"):
    if entorno != "lunarlander":
        return tabla_frozenlake(parametro, por_valor)
    con_v = next(iter(por_valor.values()))[0]["v_inicio"] is not None
    cabecera = (f"{parametro:>16s} | {'éxito eval':>14s} | {'rec. eval':>17s} | {'rec. entren. (últ. 10%)':>23s} | "
                f"{'ep. convergencia':>16s} | {'|ΔQ| final':>10s}" + (f" | {'V(inicio)':>9s}" if con_v else ""))
    filas = [cabecera, "-" * len(cabecera)]
    for v, res in por_valor.items():
        exito = np.array([r["exito"] for r in res])
        ev = np.array([r["eval_media"] for r in res])
        rec = np.array([r["rec_final"] for r in res])
        conv = [r["convergencia"] for r in res]
        if all(c is None for c in conv):
            conv_txt = "no mejora"
        else:
            conv_txt = f"{np.mean([c for c in conv if c is not None]):.0f}"
            if None in conv:
                conv_txt += f" ({conv.count(None)} no)"
        fila = (f"{str(v):>16s} | {100 * exito.mean():6.0f}% ± {100 * exito.std():3.0f}% | "
                f"{ev.mean():8.2f} ± {ev.std():6.2f} | {rec.mean():12.2f} ± {rec.std():8.2f} | "
                f"{conv_txt:>16s} | {np.mean([r['delta_q_final'] for r in res]):10.5f}")
        if con_v:
            fila += f" | {np.mean([r['v_inicio'] for r in res]):9.3f}"
        filas.append(fila)
    return "\n".join(filas)


LEYENDA_TABLA = ("(media ± desviación entre semillas · éxito y rec. eval: jugando sin explorar · "
                 "ep. convergencia: cuándo la curva hace el 90 % de su mejora · "
                 "V(inicio) = max Q en la casilla de salida)")


def dibujar_frozenlake(fig, parametro, por_valor, titulo, entorno):
    """Recompensa, pasos y exploración durante el entrenamiento, y cuándo aprende cada valor."""
    ejes = fig.subplots(2, 2)
    n_episodios = len(next(iter(por_valor.values()))[0]["curva"])
    for v, res in por_valor.items():
        for ax, clave in ((ejes[0, 0], "curva"), (ejes[0, 1], "pasos")):
            x = media_movil(res[0][clave], 100)[0]
            curvas = np.array([media_movil(r[clave], 100)[1] for r in res])
            media, desv = curvas.mean(0), curvas.std(0)
            ax.plot(x, media, label=f"{parametro}={v}")
            if len(res) > 1:
                ax.fill_between(x, media - desv, media + desv, alpha=0.2)
        ejes[1, 0].plot(res[0]["exploracion"], label=f"{parametro}={v}")
    ejes[0, 0].set(title="Recompensa (media móvil 100) = fracción que llega a la meta", ylim=(-0.03, 1.05))
    ejes[0, 0].legend()
    ejes[0, 1].set(title="Pasos por episodio (media móvil 100)")
    optimo = ENTORNOS[entorno].get("pasos_optimos")
    if optimo:
        linea = ejes[0, 1].axhline(optimo, color="k", ls="--", lw=1, label=f"camino más corto ({optimo})")
        ejes[0, 1].legend(handles=[linea], loc="upper left")      # los colores, en la primera gráfica
    ejes[1, 0].set(title="Exploración: ε (o τ con softmax; greedy no la usa)")
    for ax in (ejes[0, 0], ejes[0, 1], ejes[1, 0]):
        ax.set_xlabel("episodio")
        ax.grid(alpha=0.3)

    ax, x = ejes[1, 1], np.arange(len(por_valor))
    for k, (clave, nombre) in enumerate([("primera_meta", "primera meta"), ("convergencia", "convergencia")]):
        for i, res in enumerate(por_valor.values()):
            datos = [r[clave] for r in res if r[clave] is not None]
            pos, color = i + (k - 0.5) * 0.4, ["C7", "C4"][k]
            if datos:
                ax.bar(pos, np.mean(datos), 0.38, color=color)
                ax.text(pos, np.mean(datos), f"{np.mean(datos):.0f}", ha="center", va="bottom", fontsize=8)
            else:
                ax.text(pos, 0, "nunca", ha="center", va="bottom", fontsize=8, rotation=90)
        ax.bar(0, 0, color=["C7", "C4"][k], label=nombre)
    ax.set_xticks(x, [str(v) for v in por_valor])
    ax.set(title="Episodio de la primera meta y de la convergencia", xlabel=parametro, ylabel="episodio")
    ax.margins(y=0.35)                                             # hueco arriba para la leyenda
    ax.legend(loc="upper left", ncols=2)
    ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"{titulo} · {n_episodios} episodios")
    fig.tight_layout()


def dibujar(fig, parametro, por_valor, titulo, entorno):
    """Curvas de aprendizaje (media ± desviación entre semillas) y resultado en evaluación."""
    fig.clear()
    if entorno != "lunarlander":
        dibujar_frozenlake(fig, parametro, por_valor, titulo, entorno)
        return
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2, 1]})
    episodios = len(next(iter(por_valor.values()))[0]["curva"])
    ventana = max(100, episodios // 100)
    for v, res in por_valor.items():
        x = media_movil(res[0]["curva"], ventana)[0]
        curvas = np.array([media_movil(r["curva"], ventana)[1] for r in res])
        media, desv = curvas.mean(0), curvas.std(0)
        ax1.plot(x, media, label=f"{parametro}={v}")
        ax1.fill_between(x, media - desv, media + desv, alpha=0.2)
    ax1.set_xlabel("episodio")
    ax1.set_ylabel(f"recompensa (media móvil {ventana})")
    ax1.set_title("Entrenamiento (con exploración)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    etiquetas = [str(v) for v in por_valor]
    colores = [f"C{i}" for i in range(len(etiquetas))]
    if entorno == "lunarlander":
        # En LunarLander dice más la recompensa media que el % de aterrizajes
        datos = [[r["eval_media"] for r in res] for res in por_valor.values()]
        ax2.bar(etiquetas, [np.mean(d) for d in datos], yerr=[np.std(d) for d in datos], capsize=4, color=colores)
        ax2.axhline(ENTORNOS[entorno]["umbral_exito"], color="k", ls="--", lw=1, label="resuelto (200)")
        ax2.axhline(0, color="gray", lw=0.8)
        ax2.set_ylabel("recompensa media en evaluación")
        ax2.legend(loc="lower right")
    else:
        datos = [[100 * r["exito"] for r in res] for res in por_valor.values()]
        ax2.bar(etiquetas, [np.mean(d) for d in datos], yerr=[np.std(d) for d in datos], capsize=4, color=colores)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("éxito (%)")
    ax2.set_xlabel(parametro)
    ax2.set_title("Evaluación (sin explorar)")
    ax2.grid(alpha=0.3, axis="y")
    fig.suptitle(titulo)
    fig.tight_layout()


def guardar(fig, parametro, entorno, algoritmo, base, semillas, texto_tabla, por_valor=None, primera_semilla=0):
    """Guarda la gráfica (.png), la tabla con la base usada (.txt) y, si se da por_valor, los agentes
    entrenados (.npz: pesos de cada valor y semilla, para ver_agente_sarsa.py). Devuelve la ruta sin extensión."""
    carpeta = os.path.join(config.CARPETA_RESULTADOS, "experimentos_sarsa")
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, f"{datetime.now():%Y%m%d_%H%M%S}_{entorno}_{algoritmo}_{parametro}")
    fig.savefig(ruta + ".png", dpi=120)
    with open(ruta + ".txt", "w") as f:
        f.write(f"Algoritmo: {algoritmo}\nEntorno: {entorno}\nBase: {base}\n"
                f"Semillas: {', '.join(str(primera_semilla + i) for i in range(semillas))}\n\n"
                f"{texto_tabla}\n\n{leyenda(entorno)}\n")
    if por_valor is not None:
        guardar_agentes(ruta + ".npz", parametro, entorno, algoritmo, base, por_valor, primera_semilla)
    return ruta


def params_de_ejecucion(base, parametro, valor):
    """Los parámetros con los que se entrenó un valor del barrido (igual que en barrido())."""
    params = dict(base, **{parametro: valor})
    if parametro == "tau":
        params["politica"] = "softmax"
    return params


def guardar_agentes(archivo, parametro, entorno, algoritmo, base, por_valor, primera_semilla=0):
    """Un .npz con los pesos aprendidos de cada (valor, semilla) y lo necesario para reconstruir la política."""
    valores = list(por_valor)
    datos = {
        "algoritmo": algoritmo, "entorno": entorno, "parametro": parametro,
        "primera_semilla": primera_semilla,
        "valores": np.array([str(v) for v in valores]),
        "params": np.array([json.dumps(params_de_ejecucion(base, parametro, v)) for v in valores]),
        "eval_media": np.array([[r["eval_media"] for r in por_valor[v]] for v in valores]),
    }
    for i, v in enumerate(valores):
        for s, r in enumerate(por_valor[v]):
            datos[f"pesos_{i}_{s}"] = r["pesos"]
    np.savez_compressed(archivo, **datos)


def titulo(parametro, algoritmo, entorno, semillas):
    return (f"{algoritmo} · {ENTORNOS[entorno]['nombre']} · {parametro} · "
            f"{semillas} semilla{'s' if semillas > 1 else ''}")


# ---------------------------------------------------------------------------------------------
# Desde la terminal
# ---------------------------------------------------------------------------------------------
def leer_argumentos():
    p = argparse.ArgumentParser(description="Barridos de parámetros de SARSA")
    p.add_argument("--entorno", default="frozenlake8x8", choices=list(ENTORNOS))
    p.add_argument("--algoritmo", default=None, choices=["sarsa", "sarsa_lineal"],
                   help="por defecto: sarsa en FrozenLake, sarsa_lineal en LunarLander")
    p.add_argument("--parametro", required=True, choices=ORDEN_RECOMENDADO)
    p.add_argument("--valores", nargs="+", default=None,
                   help="valores a probar (si no se ponen, los de partida del entorno)")
    p.add_argument("--politica", default=config.POLITICA,
                   choices=["greedy", "epsilon_greedy", "softmax"],
                   help="política de la base (se ignora si --parametro es politica o tau)")
    p.add_argument("--episodios", type=int, default=None)
    p.add_argument("--semillas", type=int, default=None,
                   help="semillas por valor (por defecto: 1 en FrozenLake normal, 3 en el resto)")
    p.add_argument("--primera-semilla", type=int, default=None,
                   help="número de la primera semilla (por defecto: 42 en FrozenLake normal, 0 en el resto; p. ej. 100 para validar con semillas no usadas al ajustar)")
    p.add_argument("--eval", type=int, default=config.EPISODIOS_EVALUACION,
                   help="episodios de evaluación (sin explorar) por semilla")
    p.add_argument("--base", nargs="*", default=[], metavar="NOMBRE=VALOR",
                   help="cambia algún valor de la base, p. ej. alpha=0.2")
    return p.parse_args()


def main():
    args = leer_argumentos()
    semillas_def, primera_def = semillas_de(args.entorno)
    args.semillas = args.semillas or semillas_def
    args.primera_semilla = primera_def if args.primera_semilla is None else args.primera_semilla
    algoritmo = args.algoritmo or ENTORNOS[args.entorno]["algoritmos"][0]
    base = base_de(args.entorno, args.politica)
    if args.episodios:
        base["episodios"] = args.episodios
    for cambio in args.base:
        nombre, valor = cambio.split("=")
        base[nombre] = convertir(valor)
    valores_entorno = ENTORNOS[args.entorno]["valores"]
    if not args.valores and args.parametro not in valores_entorno:
        raise SystemExit(f"'{args.parametro}' no tiene valores de partida en {args.entorno}: usa --valores")
    valores = [convertir(v) for v in args.valores] if args.valores else valores_entorno[args.parametro]

    mensajes = avisos(base, args.parametro, valores, algoritmo, args.entorno)
    for m in mensajes:
        print(m)
    if any(m.startswith("ERROR") for m in mensajes):
        raise SystemExit(1)
    print(f"\n{titulo(args.parametro, algoritmo, args.entorno, args.semillas)} | valores: {valores}")
    print("Base: " + ", ".join(f"{k}={v}" for k, v in base.items() if k != args.parametro))
    print(f"{args.semillas} semillas x {len(valores)} valores, {base['episodios']} episodios cada una...\n")

    por_valor = barrido(args.parametro, valores, base, args.semillas, algoritmo, args.entorno, args.eval,
                        primera_semilla=args.primera_semilla,
                        progreso=lambda h, t: print(f"  {h}/{t} entrenamientos terminados", flush=True))
    texto = tabla(args.parametro, por_valor, args.entorno)
    print("\n" + texto)
    print("\n" + leyenda(args.entorno))
    print(texto_mejor(args.parametro, por_valor, args.entorno))

    fig = plt.figure(figsize=(13, 4.5) if args.entorno == "lunarlander" else (13, 8))
    dibujar(fig, args.parametro, por_valor, titulo(args.parametro, algoritmo, args.entorno, args.semillas),
            args.entorno)
    ruta = guardar(fig, args.parametro, args.entorno, algoritmo, base, args.semillas, texto, por_valor,
                   args.primera_semilla)
    print(f"\nGuardado en {ruta}.png, .txt y .npz (agentes)")
    print(f"Para ver jugar al mejor agente:  python ver_agente_sarsa.py {ruta}.npz "
          f"--valor {mejor_valor(por_valor, args.entorno)}")
    plt.show()


if __name__ == "__main__":
    main()
