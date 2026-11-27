"""
experimentos.py — Lanza los entrenamientos definidos en config.EXPERIMENTOS en paralelo y los
guarda en disco (caché), para no tener que re-entrenar cada vez que se regeneran las gráficas.

Uso desde terminal:
    python experimentos.py frozenlake                       # todos los experimentos de un entorno
    python experimentos.py lunarlander algoritmos_politicas # solo uno
    python experimentos.py lunarlander final                # el agente final de LunarLander
"""

import os

# Un hilo de BLAS por proceso: ya se paraleliza lanzando varios entrenamientos a la vez, y si cada
# proceso usa además varios hilos para las multiplicaciones de matrices de DQN, se pisan entre sí.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import config  # noqa: E402
from algoritmos import entrenar  # noqa: E402
from dqn import entrenar_dqn  # noqa: E402
from entorno import causa_terminal, crear_entorno  # noqa: E402


def construir_params(entorno, cambios=None):
    """Parámetros completos de un entrenamiento: base del entorno (+ los de DQN si toca) + cambios."""
    cambios = cambios or {}
    alg = cambios.get("algoritmo", config.PARAMS[entorno]["algoritmo"])
    extra_dqn = config.DQN[entorno] if alg == "dqn" else {}
    return {**config.PARAMS[entorno], **extra_dqn, **cambios}


def _eval_cada(entorno, params):
    if params["algoritmo"] == "dqn":
        return config.DQN_EVAL_CADA[entorno]
    return config.ENTORNOS[entorno]["eval_cada"]


def _ruta_cache(entorno, params, semilla):
    """Archivo único para (entorno, parámetros, semilla): si cambias algo en config, se re-entrena."""
    clave = (json.dumps(params, sort_keys=True)
             + f"|{semilla}|{_eval_cada(entorno, params)}|{config.ENTORNOS[entorno]['eval_episodios']}")
    h = hashlib.md5(clave.encode()).hexdigest()[:12]
    carpeta = os.path.join(config.CARPETA_RESULTADOS, "cache", entorno)
    os.makedirs(carpeta, exist_ok=True)
    return os.path.join(carpeta, f"{params['algoritmo']}_{params['politica']}_{h}_s{semilla}.pkl")


def entrenar_uno(args):
    """Entrena (o carga de la caché) una configuración con una semilla."""
    entorno, params, semilla, verbose = args
    ruta = _ruta_cache(entorno, params, semilla)
    if os.path.exists(ruta) and not config.REENTRENAR:
        with open(ruta, "rb") as f:
            return pickle.load(f)
    cfg = config.ENTORNOS[entorno]
    env = crear_entorno(entorno, params)
    funcion = entrenar_dqn if params["algoritmo"] == "dqn" else entrenar
    res = funcion(env, params, semilla, causa_fn=causa_terminal,
                  eval_cada=_eval_cada(entorno, params), eval_episodios=cfg["eval_episodios"],
                  semilla_eval=config.SEMILLA_EVAL, umbral_exito=cfg["umbral_exito"], verbose=verbose)
    env.close()
    with open(ruta, "wb") as f:
        pickle.dump(res, f)
    return res


def ejecutar_experimento(entorno, nombre_exp, n_procesos=None):
    """
    Devuelve {etiqueta_config: [resultado_semilla_1, resultado_semilla_2, ...]} para un experimento.
    Las configuraciones ya entrenadas se leen de la caché.
    """
    trabajos, etiquetas = [], []
    for etiqueta, cambios in config.EXPERIMENTOS[entorno][nombre_exp]:
        params = construir_params(entorno, cambios)
        for s in config.SEMILLAS:
            trabajos.append((entorno, params, s, False))
            etiquetas.append(etiqueta)
    t0 = time.time()
    with Pool(n_procesos or config.N_PROCESOS) as pool:
        resultados = pool.map(entrenar_uno, trabajos, chunksize=1)
    salida = {}
    for etiqueta, res in zip(etiquetas, resultados):
        salida.setdefault(etiqueta, []).append(res)
    print(f"[{entorno} / {nombre_exp}] {len(trabajos)} entrenamientos listos en {time.time() - t0:.0f}s")
    return salida


def entrenar_final(verbose=True):
    """Entrena el agente final de LunarLander con config.PARAMS_FINAL."""
    params = construir_params("lunarlander", config.PARAMS_FINAL)
    return entrenar_uno(("lunarlander", params, config.SEMILLA_FINAL, verbose))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in config.EXPERIMENTOS:
        sys.exit(f"Uso: python experimentos.py <{'|'.join(config.EXPERIMENTOS)}> [experimentos...]")
    entorno = sys.argv[1]
    for nombre in sys.argv[2:] or list(config.EXPERIMENTOS[entorno]):
        if nombre == "final":
            entrenar_final()
        else:
            ejecutar_experimento(entorno, nombre)
