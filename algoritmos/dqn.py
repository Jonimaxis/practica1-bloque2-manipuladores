"""
dqn.py — Deep Q-Network.    Responsable: ______

Q-Learning donde la tabla Q se sustituye por una red neuronal Q(s, ·; θ) que recibe el estado
(un vector, puede ser continuo) y devuelve un valor por acción. Por eso NO necesita discretizar
LunarLander. Piezas clave:
  - Memoria de repetición: guardar (s, a, r, s', terminado) y entrenar con minibatches aleatorios.
  - Red objetivo: copia de la red, actualizada cada N pasos, para calcular
        y = r + γ max_a' Q(s', a'; θ⁻)        (y = r si s' es terminal)
  - Pérdida: (Q(s, a; θ) − y)²  (o Huber)

Notas:
  - En FrozenLake el estado es un entero: hay que pasarlo a vector (one-hot) para la red.
  - Parámetros propios en config.PARAMS_DQN. Si usáis PyTorch, añadidlo a requirements.txt.

Contrato: ver algoritmos/__init__.py.
"""


def entrenar(env, params, rng):
    historial = {"recompensa": [], "pasos": [], "epsilon": []}

    # TODO: red, red objetivo, memoria de repetición y bucle de episodios
    raise NotImplementedError("DQN sin implementar")

    def politica(estado):
        ...   # acción con mayor Q según la red

    return politica, historial
