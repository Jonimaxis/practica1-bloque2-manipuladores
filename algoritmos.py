"""
algoritmos.py — Monte Carlo, SARSA y Q-Learning tabulares + evaluación de la política aprendida.

Los tres algoritmos comparten el mismo bucle de entrenamiento y solo cambian en CÓMO y CUÁNDO
actualizan la tabla Q:

  Monte Carlo (el del temario, every-visit): espera al final del episodio, recorre la trayectoria
      hacia atrás calculando el retorno real  G ← γ G + r  y hace Q(s,a) = media de TODOS los
      retornos observados para (s,a) en todos los episodios (no usa α).
  SARSA (on-policy TD(0)): actualiza en cada paso con la acción que REALMENTE se va a tomar
      Q(s,a) ← Q(s,a) + α [r + γ Q(s',a') − Q(s,a)]
  Q-Learning (off-policy TD(0)): actualiza en cada paso con la MEJOR acción del siguiente estado
      Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]

Los algoritmos son genéricos: funcionan con cualquier entorno de estados y acciones discretos
(FrozenLake, o LunarLander discretizado). DQN está en dqn.py.
"""

import time

import numpy as np

from politicas import POLITICAS, parametro_politica


def _sin_causa(env, terminated, truncated):
    return 0


def entrenar(env, params, semilla, causa_fn=None, eval_cada=0, eval_episodios=0,
             semilla_eval=10_000_000, umbral_exito=200, verbose=False):
    """
    Entrena un agente y devuelve un diccionario con la tabla Q y todas las métricas por episodio.

    params: diccionario como config.PARAMS[entorno] (algoritmo, política, α, γ, ε/τ, episodios...).
            Monte Carlo no usa α (Q es la media de los retornos).
    """
    causa_fn = causa_fn or _sin_causa
    alg = params["algoritmo"]
    elegir = POLITICAS[params["politica"]]
    alpha, gamma, n_ep = params["alpha"], params["gamma"], params["episodios"]

    rng = np.random.default_rng(semilla)
    n_s, n_a = env.observation_space.n, env.action_space.n
    Q = np.full((n_s, n_a), float(params["q_inicial"]))
    visitas = np.zeros(n_s, dtype=np.int64)       # nº de veces que se ha visitado cada estado
    n_retornos = np.zeros((n_s, n_a), dtype=np.int64)   # Monte Carlo: nº de retornos de cada (s,a) = len(M[s,a])

    # Métricas por episodio
    m = {k: np.zeros(n_ep) for k in ("recompensa", "pasos", "causa", "param_exploracion",
                                     "delta_q", "v_inicial", "frac_estados")}
    m["acciones"] = np.zeros((n_ep, n_a))         # frecuencia de cada acción en el episodio
    evals = {"episodio": [], "media": [], "std": [], "exito": [], "causas": []}

    t0 = time.time()
    for ep in range(n_ep):
        p = parametro_politica(params, ep)
        s, _ = env.reset(seed=int(semilla * 1_000_000 + ep))
        a = elegir(Q[s], rng, p)
        m["v_inicial"][ep] = Q[s].max()            # estimación de V(s0) → convergencia de la función de valor
        G = 0.0
        suma_delta = 0.0
        n_pasos = 0
        trayectoria = []                           # solo para Monte Carlo
        terminated = truncated = False

        while not (terminated or truncated):
            s2, r, terminated, truncated, _ = env.step(a)
            visitas[s] += 1
            m["acciones"][ep, a] += 1
            G += r
            n_pasos += 1
            a2 = elegir(Q[s2], rng, p) if not terminated else 0

            if alg == "montecarlo":
                trayectoria.append((s, a, r))
            else:
                if terminated:
                    objetivo = r                   # estado terminal: no hay futuro
                elif alg == "sarsa":
                    objetivo = r + gamma * Q[s2, a2]
                else:                              # qlearning
                    objetivo = r + gamma * Q[s2].max()
                delta = alpha * (objetivo - Q[s, a])
                Q[s, a] += delta
                suma_delta += abs(delta)
            s, a = s2, a2

        if alg == "montecarlo":
            # Algoritmo del temario:
            #   G ← 0;  for t = T−1 .. 0:  G ← γ G + r_{t+1};  M[s_t, a_t].append(G)
            #   Q[s, a] ← mean(M[s, a])
            # En vez de guardar la lista M[s,a] (en LunarLander serían millones de retornos) se usa la
            # media incremental, que da EXACTAMENTE el mismo valor:
            #   N[s,a] += 1;  Q[s,a] += (G − Q[s,a]) / N[s,a]
            ret = 0.0
            for (st, at, rt) in reversed(trayectoria):
                ret = gamma * ret + rt
                n_retornos[st, at] += 1
                delta = (ret - Q[st, at]) / n_retornos[st, at]
                Q[st, at] += delta
                suma_delta += abs(delta)

        m["recompensa"][ep] = G
        m["pasos"][ep] = n_pasos
        m["causa"][ep] = causa_fn(env, terminated, truncated)
        m["param_exploracion"][ep] = np.nan if p is None else p
        m["delta_q"][ep] = suma_delta / n_pasos
        m["frac_estados"][ep] = np.count_nonzero(visitas) / n_s
        m["acciones"][ep] /= n_pasos

        if eval_cada and (ep + 1) % eval_cada == 0:
            ev = evaluar(env, Q, eval_episodios, semilla_eval, causa_fn)
            registrar_evaluacion(evals, ev, ep, m, umbral_exito, t0, verbose)

    return {"Q": Q, "visitas": visitas, "metricas": m,
            "evals": {k: np.array(v) for k, v in evals.items()},
            "tiempo": time.time() - t0, "params": dict(params), "semilla": semilla}


def registrar_evaluacion(evals, ev, ep, m, umbral_exito, t0, verbose):
    """Guarda el resultado de una evaluación intermedia de la política greedy (común a todos los algoritmos)."""
    n = len(ev["recompensa"])
    evals["episodio"].append(ep + 1)
    evals["media"].append(ev["recompensa"].mean())
    evals["std"].append(ev["recompensa"].std())
    evals["exito"].append(np.mean(ev["recompensa"] >= umbral_exito))
    evals["causas"].append(np.bincount(ev["causa"].astype(int), minlength=4) / n)
    if verbose:
        print(f"  ep {ep + 1:6d} | media móvil {m['recompensa'][max(0, ep - 199):ep + 1].mean():8.1f} "
              f"| eval greedy {evals['media'][-1]:8.1f} | éxito {evals['exito'][-1]:.0%} "
              f"| {time.time() - t0:5.0f}s", flush=True)


def evaluar(env, Q, n_episodios, semilla0, causa_fn=None, guardar_trayectorias=0):
    """
    Ejecuta la política GREEDY (sin exploración) durante n episodios con semillas fijas.
    Q puede ser una tabla (algoritmos tabulares) o una función estado → valores Q (DQN).
    Si guardar_trayectorias > 0, guarda las observaciones continuas, acciones y recompensas de
    los primeros episodios (para dibujar la evolución temporal de las variables del entorno).
    """
    causa_fn = causa_fn or _sin_causa
    q_de = Q if callable(Q) else Q.__getitem__
    rec, pasos, causas, trays = np.zeros(n_episodios), np.zeros(n_episodios), np.zeros(n_episodios), []
    for k in range(n_episodios):
        s, _ = env.reset(seed=int(semilla0 + k))
        guardar = k < guardar_trayectorias
        tray = {"obs": [], "acciones": [], "recompensas": []}
        if guardar:
            tray["obs"].append(np.array(getattr(env, "obs_continua", s)))
        terminated = truncated = False
        G, n = 0.0, 0
        while not (terminated or truncated):
            a = int(np.argmax(q_de(s)))
            s, r, terminated, truncated, _ = env.step(a)
            G += r
            n += 1
            if guardar:
                tray["obs"].append(np.array(getattr(env, "obs_continua", s)))
                tray["acciones"].append(a)
                tray["recompensas"].append(r)
        rec[k], pasos[k], causas[k] = G, n, causa_fn(env, terminated, truncated)
        if guardar:
            trays.append({k2: np.array(v) for k2, v in tray.items()} | {"causa": causas[k]})
    return {"recompensa": rec, "pasos": pasos, "causa": causas, "trayectorias": trays}
