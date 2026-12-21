import argparse
import os
import time
import numpy as np
import torch

import config
from dqn import RedQ, _codificar_estado, _obtener_dim_estado, entrenar
from entorno import CAUSAS, causa_terminal, crear_entorno
from politicas import greedy

ENTORNO = "lunarlander"
RUTA_MODELO = os.path.join(config.CARPETA_RESULTADOS, ENTORNO, "modelos", "dqn_top_lunarlander.pt")


def obtener_params_top():
    """Devuelve la configuración exacta de la combinación ganadora."""
    return {
        **config.PARAMS[ENTORNO],
        **config.DQN[ENTORNO],
        "algoritmo": "dqn",
        "capas_ocultas": [256, 256],
        "activacion": "relu",
        "politica": "softmax",
        "tau_inicial": 5.0,
        "tau_min": 0.05,
        "lr": 5e-4,
        "gamma": 0.99,
        "batch": 64,
        "buffer": 100_000,
        "inicio_aprendizaje": 5000,
        "entrenar_cada": 4,
        "actualizar_objetivo_cada": 1000,
        "episodios": 1500,
    }


def evaluar_agente(env, politica, n_episodios, semilla_base, umbral_exito):
    """Evalúa la política greedy final en episodios independientes."""
    recompensas, pasos, causas = [], [], []
    for ep in range(n_episodios):
        obs, _ = env.reset(seed=semilla_base + ep)
        terminated = truncated = False
        g, n = 0.0, 0
        while not (terminated or truncated):
            obs, r, terminated, truncated, _ = env.step(politica(obs))
            g += r
            n += 1
        recompensas.append(g)
        pasos.append(n)
        causas.append(causa_terminal(env, terminated, truncated))

    recompensas = np.array(recompensas, dtype=float)
    return {
        "rec_media": float(recompensas.mean()),
        "rec_std": float(recompensas.std()),
        "exito": float(np.mean(recompensas >= umbral_exito) * 100.0),
        "pasos_medios": float(np.mean(pasos)),
        "causas": causas,
    }


def entrenar_top(semilla=2, n_eval=50):
    cfg_ent = config.ENTORNOS[ENTORNO]
    params_base = obtener_params_top()

    # Entorno de entrenamiento (con refuerzo de apagado en suelo)
    params_train = {**params_base, "penalizar_suelo": True}
    env_train = crear_entorno(ENTORNO, params_train)

    # Entorno de evaluación (reglas estándar sin modificar)
    params_eval = {**params_base, "penalizar_suelo": False}
    env_eval = crear_entorno(ENTORNO, params_eval)

    print(f"\n{'=' * 85}")
    print(f"ENTRENANDO DQN GANADOR ({ENTORNO} | semilla={semilla})")
    print(f"Configuración: {params_train['capas_ocultas']} | {params_train['activacion']} | {params_train['politica']} | {params_train['episodios']} ep")
    print(f"{'=' * 85}")

    rng = np.random.default_rng(semilla)

    t0 = time.time()
    politica, _ = entrenar(env_train, params_train, rng)
    tiempo = time.time() - t0

    ev = evaluar_agente(env_eval, politica, n_eval, config.SEMILLA_EVAL, cfg_ent["umbral_exito"])
    env_train.close()
    env_eval.close()

    nombres_causas = CAUSAS[ENTORNO]
    resumen_causas = ", ".join(
        f"{nombres_causas[c].split()[0]}: {np.mean(np.array(ev['causas']) == c) * 100:.0f}%"
        for c in nombres_causas if nombres_causas[c] != "-"
    )

    print(f"  Tiempo entrenamiento : {tiempo:.1f} s")
    print(f"  Recompensa evaluación: {ev['rec_media']:.1f} ± {ev['rec_std']:.1f} ({n_eval} episodios)")
    print(f"  Tasa de éxito (≥{cfg_ent['umbral_exito']}): {ev['exito']:.1f}%")
    print(f"  Pasos medios         : {ev['pasos_medios']:.1f}")
    print(f"  Causas terminales    : {resumen_causas}")

    if hasattr(politica, "red"):
        os.makedirs(os.path.dirname(RUTA_MODELO), exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in politica.red.state_dict().items()},
                "params": params_eval,
                "semilla": semilla,
                "exito_medio": ev["exito"],
                "rec_media": ev["rec_media"],
            },
            RUTA_MODELO,
        )
        print(f"  Pesos guardados en   : {RUTA_MODELO}")


def simular(n_episodios=5):
    """Abre la ventana visual (render_mode='human') usando los pesos guardados."""
    ruta = RUTA_MODELO if os.path.exists(RUTA_MODELO) else "resultados/lunarlander/modelos/dqn_top_lunarlander.pt"
    if not os.path.exists(ruta):
        raise FileNotFoundError("No hay pesos guardados. Ejecuta primero: python3 dqn_top_lunarlander.py")

    ckpt = torch.load(ruta, map_location="cpu", weights_only=False)
    params = {**ckpt.get("params", obtener_params_top()), "penalizar_suelo": False}

    env = crear_entorno(ENTORNO, params, render_mode="human")
    dim_estado, es_discreto = _obtener_dim_estado(env)
    red = RedQ(
        dim_estado,
        env.action_space.n,
        capas_ocultas=params.get("capas_ocultas", [256, 256]),
        activacion=params.get("activacion", "relu"),
    )
    red.load_state_dict(ckpt["state_dict"])
    red.eval()

    rng = np.random.default_rng(config.SEMILLA_EVAL)
    print(f"\nSimulando {n_episodios} episodios desde {ruta} (semilla={ckpt.get('semilla', '?')})...")
    for ep in range(n_episodios):
        obs, _ = env.reset(seed=config.SEMILLA_EVAL + 2000 + ep)
        terminated = truncated = False
        recompensa_total = 0.0
        pasos = 0

        while not (terminated or truncated):
            vec = _codificar_estado(obs, dim_estado, es_discreto)
            with torch.no_grad():
                q_vals = red(torch.from_numpy(vec).unsqueeze(0)).squeeze(0).numpy()
            obs, r, terminated, truncated, _ = env.step(greedy(q_vals, rng))
            recompensa_total += r
            pasos += 1

        causa = CAUSAS[ENTORNO][causa_terminal(env, terminated, truncated)]
        print(f"  Episodio {ep + 1}: recompensa={recompensa_total:6.1f} | pasos={pasos:3d} | resultado={causa}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DQN ganador en LunarLander-v3 (1 semilla)")
    parser.add_argument("--simular", action="store_true", help="Visualiza episodios con los pesos guardados")
    parser.add_argument("--semilla", type=int, default=2, help="Semilla de entrenamiento (por defecto: 2)")
    parser.add_argument("--episodios-eval", type=int, default=50, help="Episodios de evaluación")
    args = parser.parse_args()

    if args.simular:
        simular(n_episodios=5)
    else:
        entrenar_top(semilla=args.semilla, n_eval=args.episodios_eval)
