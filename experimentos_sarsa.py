"""
experimentos_sarsa.py — Barridos de parámetros de SARSA.    Responsable: Mario

Toma una BASE de parámetros y cambia UN SOLO parámetro cada vez, con varias semillas, para ver su
efecto aislado. Entornos:
    frozenlake               FrozenLake 4x4 normal (determinista), el de config.py
    frozenlake_resbaladizo   FrozenLake 4x4 resbaladizo
    lunarlander              LunarLander (solo con sarsa_lineal: el estado es continuo)
Algoritmos: sarsa (tabla, algoritmos/sarsa.py) y sarsa_lineal (aproximación lineal, sarsa_lineal.py).

Con ventana (recomendado):   python interfaz_sarsa.py
Desde la terminal:
    python experimentos_sarsa.py --parametro politica
    python experimentos_sarsa.py --entorno lunarlander --parametro alpha
    python experimentos_sarsa.py --parametro alpha --valores 0.05 0.1 0.2 --semillas 5
    python experimentos_sarsa.py --parametro gamma --base alpha=0.2  # cambia la base sin tocar config.py

Imprime una tabla y guarda una gráfica en resultados/experimentos_sarsa/.
"""

import argparse
import importlib
import multiprocessing
import os
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "1")    # un núcleo por entrenamiento (van en paralelo)

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

import config
from graficas import media_movil
from main import evaluar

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

ENTORNOS = {
    "frozenlake": {
        "nombre": "FrozenLake normal",
        "kwargs": dict(id=config.ENTORNOS["frozenlake"]["id"], map_name=config.ENTORNOS["frozenlake"]["map_name"],
                       is_slippery=False),
        "umbral_exito": config.UMBRAL_EXITO["frozenlake"],
        "algoritmos": ["sarsa", "sarsa_lineal"],
        "base": dict(config.PARAMS),                 # la de config.py
        "valores": _FROZENLAKE_VALORES,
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
        # Base probada con sarsa_lineal (2000 episodios, 3 semillas): llega a aterrizar (≥ 200)
        # en algunas semillas, con mucha variación entre ellas
        "base": dict(episodios=1500, alpha=0.005, gamma=0.99, eps_inicial=1.0, eps_min=0.01,
                     eps_decaimiento=0.99, tau=1.0, orden_fourier=3, acoplamiento=2),
        "valores": {
            "politica":        ["greedy", "epsilon_greedy", "softmax"],
            "alpha":           [0.002, 0.005, 0.01],
            "gamma":           [0.95, 0.98, 0.99, 0.995],
            "eps_min":         [0.01, 0.05, 0.1],
            "eps_decaimiento": [0.98, 0.99, 0.995],
            "tau":             [0.5, 1, 2, 5],       # aquí Q vale decenas: τ mucho mayor que en FrozenLake
            "orden_fourier":   [2, 3, 4],
        },
    },
}

# Del parámetro que más cambia el resultado al ajuste fino
ORDEN_RECOMENDADO = ["politica", "alpha", "gamma", "eps_min", "eps_decaimiento", "tau", "orden_fourier"]


def parametros_de(entorno, algoritmo):
    """Parámetros que tiene sentido barrer, en el orden recomendado."""
    valores = ENTORNOS[entorno]["valores"]
    return [p for p in ORDEN_RECOMENDADO if p in valores and (p != "orden_fourier" or algoritmo == "sarsa_lineal")]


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


def una_ejecucion(tarea):
    """Entrena y evalúa un algoritmo con unos parámetros y una semilla. Se ejecuta en paralelo."""
    algoritmo, entorno, params, semilla, n_eval = tarea
    cfg = ENTORNOS[entorno]
    rng = np.random.default_rng(semilla)
    env = gym.make(**cfg["kwargs"])
    politica, historial = importlib.import_module(f"algoritmos.{algoritmo}").entrenar(env, params, rng)
    recompensas_eval = evaluar(env, politica, n_eval, rng)
    env.close()
    rec = np.array(historial["recompensa"])
    return {
        "curva": rec,
        "exito": float(np.mean(recompensas_eval >= cfg["umbral_exito"])),
        "eval_media": float(recompensas_eval.mean()),
        "rec_final": float(rec[-len(rec) // 10:].mean()),
        "convergencia": episodio_convergencia(rec),
        "delta_q_final": float(np.mean(historial["delta_q"][-len(rec) // 10:])),
        # Lo que el agente cree que vale la casilla de salida (solo FrozenLake, que tiene tabla Q)
        "v_inicio": float(historial["Q"][0].max()) if "Q" in historial else None,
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


def barrido(parametro, valores, base, semillas, algoritmo, entorno, n_eval, progreso=None):
    """Entrena con base[parametro] = cada valor, con 'semillas' semillas (0, 1, 2...).
    Devuelve {valor: [resultado de cada semilla]}. progreso(hechas, total) se llama tras cada una."""
    base = dict(base)
    if parametro == "tau":
        base["politica"] = "softmax"        # τ solo tiene sentido con softmax
    tareas = [(algoritmo, entorno, dict(base, **{parametro: v}), s, n_eval)
              for v in valores for s in range(semillas)]
    salidas = []
    # "spawn": procesos nuevos y limpios (seguro también cuando se lanza desde la ventana)
    with multiprocessing.get_context("spawn").Pool() as pool:
        for salida in pool.imap(una_ejecucion, tareas):
            salidas.append(salida)
            if progreso:
                progreso(len(salidas), len(tareas))
    return {v: salidas[i * semillas:(i + 1) * semillas] for i, v in enumerate(valores)}


def mejor_valor(por_valor):
    """El de más recompensa media en evaluación (en FrozenLake es lo mismo que la tasa de éxito;
    en LunarLander dice más que el % de aterrizajes). En empate, el de más recompensa entrenando."""
    return max(por_valor, key=lambda v: (np.mean([r["eval_media"] for r in por_valor[v]]),
                                         np.mean([r["rec_final"] for r in por_valor[v]])))


def tabla(parametro, por_valor):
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


def dibujar(fig, parametro, por_valor, titulo, entorno):
    """Curvas de aprendizaje (media ± desviación entre semillas) y resultado en evaluación."""
    fig.clear()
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


def guardar(fig, parametro, entorno, algoritmo, base, semillas, texto_tabla):
    """Guarda la gráfica (.png) y la tabla con la base usada (.txt). Devuelve la ruta sin extensión."""
    carpeta = os.path.join(config.CARPETA_RESULTADOS, "experimentos_sarsa")
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, f"{datetime.now():%Y%m%d_%H%M%S}_{entorno}_{algoritmo}_{parametro}")
    fig.savefig(ruta + ".png", dpi=120)
    with open(ruta + ".txt", "w") as f:
        f.write(f"Algoritmo: {algoritmo}\nEntorno: {entorno}\nBase: {base}\nSemillas: {semillas}\n\n"
                f"{texto_tabla}\n\n{LEYENDA_TABLA}\n")
    return ruta


def titulo(parametro, algoritmo, entorno, semillas):
    return f"{algoritmo} · {ENTORNOS[entorno]['nombre']} · {parametro} · {semillas} semillas"


# ---------------------------------------------------------------------------------------------
# Desde la terminal
# ---------------------------------------------------------------------------------------------
def leer_argumentos():
    p = argparse.ArgumentParser(description="Barridos de parámetros de SARSA")
    p.add_argument("--entorno", default="frozenlake", choices=list(ENTORNOS))
    p.add_argument("--algoritmo", default=None, choices=["sarsa", "sarsa_lineal"],
                   help="por defecto: sarsa en FrozenLake, sarsa_lineal en LunarLander")
    p.add_argument("--parametro", required=True, choices=ORDEN_RECOMENDADO)
    p.add_argument("--valores", nargs="+", default=None,
                   help="valores a probar (si no se ponen, los de partida del entorno)")
    p.add_argument("--politica", default=config.POLITICA,
                   choices=["greedy", "epsilon_greedy", "softmax"],
                   help="política de la base (se ignora si --parametro es politica o tau)")
    p.add_argument("--episodios", type=int, default=None)
    p.add_argument("--semillas", type=int, default=3, help="semillas por valor (0, 1, 2...)")
    p.add_argument("--eval", type=int, default=config.EPISODIOS_EVALUACION,
                   help="episodios de evaluación (sin explorar) por semilla")
    p.add_argument("--base", nargs="*", default=[], metavar="NOMBRE=VALOR",
                   help="cambia algún valor de la base, p. ej. alpha=0.2")
    return p.parse_args()


def main():
    args = leer_argumentos()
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
                        progreso=lambda h, t: print(f"  {h}/{t} entrenamientos terminados", flush=True))
    texto = tabla(args.parametro, por_valor)
    print("\n" + texto)
    print("\n" + LEYENDA_TABLA)
    print(f"Mejor valor: {args.parametro} = {mejor_valor(por_valor)}")

    fig = plt.figure(figsize=(13, 4.5))
    dibujar(fig, args.parametro, por_valor, titulo(args.parametro, algoritmo, args.entorno, args.semillas),
            args.entorno)
    ruta = guardar(fig, args.parametro, args.entorno, algoritmo, base, args.semillas, texto)
    print(f"\nGuardado en {ruta}.png y .txt")
    plt.show()


if __name__ == "__main__":
    main()
