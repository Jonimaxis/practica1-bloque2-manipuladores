"""
sarsa_lineal.py — SARSA con aproximación LINEAL de Q.    Responsable: Mario

Es el mismo SARSA de sarsa.py, pero sin tabla: en vez de guardar un número por cada (estado, acción),
Q se CALCULA a partir de unas características del estado:

    q(s, a) = w_a · φ(s)         (un vector de pesos w_a por acción; φ(s) = características de s)

Así funciona con estados continuos (LunarLander: 8 números reales) sin discretizar.

Actualización (SARSA "semi-gradiente"): el mismo error TD que en la tabla,
    δ = r + γ·q(s', a') − q(s, a)          (si s' es terminal: δ = r − q(s, a))
pero en vez de corregir una casilla se corrigen los pesos de la acción a:
    w_a ← w_a + α · δ · φ(s)
Cada peso se mueve en proporción a cuánto "participa" su característica en q(s, a).

Características φ(s):
  - Estado discreto (FrozenLake): one-hot (un 1 en la posición del estado, 0 en el resto).
    Entonces w_a · φ(s) = w_a[s]: es EXACTAMENTE la tabla Q, y este archivo da el mismo resultado
    que sarsa.py. Sirve para comprobar que la implementación está bien.
  - Estado continuo (LunarLander): base de Fourier. Cada característica es una onda coseno
        φ_c(s) = cos(π · c · s̃)       (s̃ = estado normalizado a [0, 1])
    con c un vector de enteros 0..orden. Ondas lentas (c pequeño) dan la forma general de Q y
    ondas rápidas (c grande) los detalles. Para que no salgan demasiadas, cada onda combina como
    mucho 'acoplamiento' variables a la vez (2: efectos de cada variable y de cada pareja).
    Como las ondas rápidas cambian más deprisa, su α se divide por |c| (Konidaris et al., 2011).

Parámetros que usa además de los de SARSA (con valor por defecto):
    orden_fourier = 3      frecuencia máxima de cada onda (más orden: más detalle, más pesos)
    acoplamiento  = 2      cuántas variables puede mezclar una misma onda
    alpha_decaimiento = 1  tras cada episodio α ← max(alpha_min, α·alpha_decaimiento), como ε.
    alpha_min = 0          Con 1 (por defecto) α no cambia. Un α que baja deja que los pesos se
                           asienten al final en vez de seguir oscilando (con α fijo, SARSA no
                           tiene garantía de converger).

Contrato: ver algoritmos/__init__.py. Como no hay tabla, el historial no lleva "Q" sino "W" (pesos).
"""

import itertools

import numpy as np
from gymnasium import spaces

from politicas import POLITICAS, actualizar_epsilon, greedy

# Rango en el que se normaliza cada variable de LunarLander (lo que fuera de él se recorta).
# Los límites oficiales del entorno (±10 en velocidades...) son mucho más anchos que lo que se ve
# de verdad, y normalizar con ellos dejaría casi todos los estados apelotonados en el centro.
#                  x      y      vx     vy     ángulo  vel. ang.  pata izq.  pata der.
RANGOS_LUNARLANDER = [(-1, 1), (-0.3, 1.6), (-2, 2), (-2, 0.6), (-1.5, 1.5), (-3, 3), (0, 1), (0, 1)]


class Caracteristicas:
    """Convierte un estado en el vector de características φ(s)."""

    def __init__(self, espacio, orden=3, acoplamiento=2):
        if isinstance(espacio, spaces.Discrete):
            self.tipo = "one-hot"
            self.n = int(espacio.n)
            self.escala_alpha = np.ones(self.n)
            return

        self.tipo = "fourier"
        d = espacio.shape[0]
        rangos = np.array(RANGOS_LUNARLANDER if d == 8 else list(zip(espacio.low, espacio.high)), dtype=float)
        self.bajo, self.alto = rangos[:, 0], rangos[:, 1]
        # Coeficientes c: todos los vectores con valores 0..orden y como mucho 'acoplamiento' no nulos
        coefs = [np.zeros(d)]
        for k in range(1, acoplamiento + 1):
            for variables in itertools.combinations(range(d), k):
                for valores in itertools.product(range(1, orden + 1), repeat=k):
                    c = np.zeros(d)
                    c[list(variables)] = valores
                    coefs.append(c)
        self.C = np.array(coefs)                      # (n_características, d)
        self.n = len(self.C)
        normas = np.linalg.norm(self.C, axis=1)
        self.escala_alpha = 1.0 / np.where(normas == 0, 1.0, normas)

    def __call__(self, estado):
        if self.tipo == "one-hot":
            phi = np.zeros(self.n)
            phi[estado] = 1.0
            return phi
        s = (np.clip(estado, self.bajo, self.alto) - self.bajo) / (self.alto - self.bajo)   # a [0, 1]
        return np.cos(np.pi * self.C @ s)


def entrenar(env, params, rng):
    phi = Caracteristicas(env.observation_space, int(params.get("orden_fourier", 3)),
                          int(params.get("acoplamiento", 2)))
    n_acciones = env.action_space.n
    W = np.zeros((n_acciones, phi.n))                # pesos: q(s, a) = W[a] · φ(s)
    historial = {"recompensa": [], "pasos": [], "epsilon": [], "delta_q": []}

    alpha_actual = params["alpha"]
    alpha = alpha_actual * phi.escala_alpha          # un α por característica (igual a α en one-hot)
    gamma = params["gamma"]
    nombre_politica = params["politica"]
    elegir = POLITICAS[nombre_politica]
    epsilon = params["eps_inicial"]

    for _ in range(params["episodios"]):
        parametro = params["tau"] if nombre_politica == "softmax" else epsilon

        estado, _ = env.reset(seed=int(rng.integers(1_000_000)))
        f = phi(estado)
        q = W @ f                                    # q(s, ·): un valor por acción, como una fila de la tabla
        accion = elegir(q, rng, parametro)
        terminado = truncado = False
        recompensa_total, pasos, suma_delta = 0.0, 0, 0.0

        while not (terminado or truncado):
            estado_sig, recompensa, terminado, truncado, _ = env.step(accion)

            if terminado:
                objetivo = recompensa
            else:
                f_sig = phi(estado_sig)
                q_sig = W @ f_sig
                accion_sig = elegir(q_sig, rng, parametro)        # A': la que se va a tomar de verdad
                objetivo = recompensa + gamma * q_sig[accion_sig]

            error_td = objetivo - q[accion]
            W[accion] += alpha * error_td * f                     # w_a ← w_a + α·δ·φ(s)

            recompensa_total += recompensa
            pasos += 1
            suma_delta += abs(alpha_actual * error_td)            # en one-hot = |ΔQ| de la tabla
            if not terminado:
                f, q, accion = f_sig, q_sig, accion_sig
                # q_sig se calculó con los pesos de antes de actualizar: se recalcula para s'
                q = W @ f

        historial["recompensa"].append(recompensa_total)
        historial["pasos"].append(pasos)
        historial["epsilon"].append(parametro)
        historial["delta_q"].append(suma_delta / pasos)

        epsilon = actualizar_epsilon(epsilon, params)
        if params.get("alpha_decaimiento", 1.0) != 1.0:
            alpha_actual = max(params.get("alpha_min", 0.0), alpha_actual * params["alpha_decaimiento"])
            alpha = alpha_actual * phi.escala_alpha

    def politica(estado):
        return greedy(W @ phi(estado), rng)

    politica.W = W
    politica.phi = phi
    historial["W"] = W
    if phi.tipo == "one-hot":
        historial["Q"] = W.T.copy()                  # en FrozenLake los pesos SON la tabla Q
    return politica, historial
