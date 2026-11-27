"""
politicas.py — Políticas de selección de acción y esquemas de decaimiento de ε / τ.

  - greedy:          siempre la acción con mayor Q (sin exploración explícita).
  - epsilon_greedy:  con probabilidad ε acción aleatoria (explorar), si no la mejor (explotar).
  - softmax:         elige cada acción con probabilidad ∝ exp(Q/τ) (exploración "inteligente":
                     las acciones casi tan buenas como la mejor se prueban más que las malas).
"""

import numpy as np


def argmax_aleatorio(q_fila, rng):
    """argmax que deshace empates al azar (con Q inicial = 0 todas las acciones empatan al principio)."""
    maximo = q_fila.max()
    candidatas = np.flatnonzero(q_fila == maximo)
    return int(candidatas[0]) if len(candidatas) == 1 else int(rng.choice(candidatas))


def greedy(q_fila, rng, _param=None):
    return argmax_aleatorio(q_fila, rng)


def epsilon_greedy(q_fila, rng, epsilon):
    if rng.random() < epsilon:
        return int(rng.integers(len(q_fila)))      # explorar
    return argmax_aleatorio(q_fila, rng)            # explotar


def softmax(q_fila, rng, tau):
    z = (q_fila - q_fila.max()) / tau               # restar el máximo evita overflow en exp
    p = np.exp(z)
    p /= p.sum()
    return int(rng.choice(len(q_fila), p=p))


POLITICAS = {"greedy": greedy, "epsilon_greedy": epsilon_greedy, "softmax": softmax}


def valor_decaido(inicial, minimo, episodio, n_episodios, fraccion, tipo="lineal"):
    """
    Valor de ε (o τ) en un episodio dado.
    Decae de 'inicial' a 'minimo' durante la fracción 'fraccion' del entrenamiento y después
    se queda en 'minimo' → al principio se explora mucho y luego se explota gradualmente, pero
    nunca se deja de explorar del todo.
    """
    fin = max(1, int(fraccion * n_episodios))
    if episodio >= fin:
        return minimo
    if tipo == "exponencial":
        return inicial * (minimo / inicial) ** (episodio / fin)
    return inicial + (minimo - inicial) * episodio / fin


def parametro_politica(params, episodio):
    """Devuelve el parámetro de exploración (ε o τ) que toca en este episodio, o None para greedy."""
    pol = params["politica"]
    n, f, tipo = params["episodios"], params["eps_fraccion_decaimiento"], params["tipo_decaimiento"]
    if pol == "epsilon_greedy":
        return valor_decaido(params["eps_inicial"], params["eps_min"], episodio, n, f, tipo)
    if pol == "softmax":
        return valor_decaido(params["tau_inicial"], params["tau_min"], episodio, n, f, tipo)
    return None
