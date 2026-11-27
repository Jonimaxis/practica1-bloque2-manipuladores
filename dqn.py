"""
dqn.py — Deep Q-Network (DQN) implementada solo con numpy.

DQN es Q-Learning en el que la tabla Q(s, a) se sustituye por una red neuronal Q(s, ·; θ) que
recibe el estado (un vector, puede ser continuo) y devuelve el valor de cada acción. Por eso NO
necesita discretizar LunarLander. Para que el entrenamiento sea estable usa dos ideas clave:

  1. Memoria de repetición (replay buffer): se guardan las transiciones (s, a, r, s', fin) y la red
     se entrena con minibatches aleatorios de ellas → rompe la correlación entre pasos seguidos y
     reutiliza cada experiencia muchas veces.
  2. Red objetivo (target network): el objetivo  y = r + γ max_a' Q(s', a'; θ⁻)  se calcula con una
     copia θ⁻ de la red que solo se actualiza cada C pasos → el objetivo no "se mueve" en cada paso.

Pérdida: Huber sobre el error TD (como en el artículo original de DQN), optimizador Adam.
"""

import time

import numpy as np

from algoritmos import evaluar, registrar_evaluacion
from politicas import POLITICAS, parametro_politica


class RedQ:
    """Perceptrón multicapa (capas densas + ReLU, salida lineal) con su propio optimizador Adam."""

    def __init__(self, n_entradas, capas_ocultas, n_acciones, lr, rng):
        tam = [n_entradas] + list(capas_ocultas) + [n_acciones]
        self.W = [rng.normal(0.0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(tam[:-1], tam[1:])]   # init. He
        self.b = [np.zeros(b) for b in tam[1:]]
        self.lr, self.t = lr, 0
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]

    def forward(self, X):
        activaciones = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)      # ReLU en las capas ocultas
            activaciones.append(h)
        return h, activaciones

    def q(self, s):
        """Valores Q de un único estado (vector) → array de n_acciones."""
        return self.forward(np.asarray(s)[None, :])[0][0]

    def entrenar(self, X, A, Y):
        """Un paso de descenso de gradiente sobre la pérdida Huber entre Q(X, A) y el objetivo Y."""
        Qp, act = self.forward(X)
        filas = np.arange(len(A))
        error = Qp[filas, A] - Y
        grad = np.zeros_like(Qp)
        grad[filas, A] = np.clip(error, -1.0, 1.0) / len(A)   # derivada de la pérdida Huber
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i in reversed(range(len(self.W))):
            gW = act[i].T @ grad
            gb = grad.sum(0)
            if i > 0:
                grad = (grad @ self.W[i].T) * (act[i] > 0)    # retropropagación a través de la ReLU
            for p, g, m, v in ((self.W, gW, self.mW, self.vW), (self.b, gb, self.mb, self.vb)):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g * g
                mh = m[i] / (1 - b1 ** self.t)
                vh = v[i] / (1 - b2 ** self.t)
                p[i] -= self.lr * mh / (np.sqrt(vh) + eps)
        return float(np.mean(np.abs(error)))

    def copiar_pesos(self, otra):
        self.W = [w.copy() for w in otra.W]
        self.b = [b.copy() for b in otra.b]


class MemoriaRepeticion:
    """Buffer circular de transiciones (s, a, r, s', terminado)."""

    def __init__(self, capacidad, n_entradas):
        self.S = np.zeros((capacidad, n_entradas))
        self.S2 = np.zeros((capacidad, n_entradas))
        self.A = np.zeros(capacidad, dtype=np.int64)
        self.R = np.zeros(capacidad)
        self.D = np.zeros(capacidad)
        self.cap, self.i, self.n = capacidad, 0, 0

    def guardar(self, s, a, r, s2, terminado):
        self.S[self.i], self.A[self.i], self.R[self.i], self.S2[self.i], self.D[self.i] = s, a, r, s2, terminado
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def muestrear(self, k, rng):
        idx = rng.integers(0, self.n, size=k)
        return self.S[idx], self.A[idx], self.R[idx], self.S2[idx], self.D[idx]


def entrenar_dqn(env, params, semilla, causa_fn=None, eval_cada=0, eval_episodios=0,
                 semilla_eval=10_000_000, umbral_exito=200, verbose=False):
    """
    Entrena una DQN. Devuelve un diccionario con la misma estructura que algoritmos.entrenar()
    (mismas métricas por episodio), para poder comparar todos los algoritmos con las mismas gráficas.
    """
    elegir = POLITICAS[params["politica"]]
    gamma, n_ep = params["gamma"], params["episodios"]
    rng = np.random.default_rng(semilla)
    n_in, n_a = env.observation_space.shape[0], env.action_space.n

    red = RedQ(n_in, params["capas_ocultas"], n_a, params["lr"], rng)
    objetivo = RedQ(n_in, params["capas_ocultas"], n_a, params["lr"], rng)
    objetivo.copiar_pesos(red)
    memoria = MemoriaRepeticion(params["buffer"], n_in)

    m = {k: np.zeros(n_ep) for k in ("recompensa", "pasos", "causa", "param_exploracion",
                                     "delta_q", "v_inicial", "frac_estados")}
    m["frac_estados"][:] = np.nan          # no aplica: no hay tabla de estados
    m["acciones"] = np.zeros((n_ep, n_a))
    evals = {"episodio": [], "media": [], "std": [], "exito": [], "causas": []}

    pasos_totales = 0
    t0 = time.time()
    for ep in range(n_ep):
        p = parametro_politica(params, ep)
        s, _ = env.reset(seed=int(semilla * 1_000_000 + ep))
        m["v_inicial"][ep] = red.q(s).max()
        G, n_pasos, errores = 0.0, 0, []
        terminated = truncated = False

        while not (terminated or truncated):
            a = elegir(red.q(s), rng, p)
            s2, r, terminated, truncated, _ = env.step(a)
            # Solo 'terminated' corta el valor futuro: si se trunca por tiempo, el estado no es terminal
            memoria.guardar(s, a, r, s2, float(terminated))
            m["acciones"][ep, a] += 1
            G += r
            n_pasos += 1
            pasos_totales += 1

            if pasos_totales >= params["inicio_aprendizaje"] and pasos_totales % params["entrenar_cada"] == 0:
                S, A, R, S2, D = memoria.muestrear(params["batch"], rng)
                Y = R + gamma * (1.0 - D) * objetivo.forward(S2)[0].max(1)
                errores.append(red.entrenar(S, A, Y))
            if pasos_totales % params["actualizar_objetivo_cada"] == 0:
                objetivo.copiar_pesos(red)
            s = s2

        m["recompensa"][ep] = G
        m["pasos"][ep] = n_pasos
        m["causa"][ep] = causa_fn(env, terminated, truncated) if causa_fn else 0
        m["param_exploracion"][ep] = np.nan if p is None else p
        m["delta_q"][ep] = np.mean(errores) if errores else np.nan    # |error TD| medio
        m["acciones"][ep] /= n_pasos

        if eval_cada and (ep + 1) % eval_cada == 0:
            ev = evaluar(env, red.q, eval_episodios, semilla_eval, causa_fn)
            registrar_evaluacion(evals, ev, ep, m, umbral_exito, t0, verbose)

    return {"Q": None, "red": red, "visitas": None, "metricas": m,
            "evals": {k: np.array(v) for k, v in evals.items()},
            "tiempo": time.time() - t0, "params": dict(params), "semilla": semilla}
