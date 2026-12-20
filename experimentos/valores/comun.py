"""
comun.py — Condiciones COMUNES a todos los experimentos de la memoria. Si se cambia algo aquí, hay que
volver a lanzar los experimentos de TODOS: si no, las gráficas dejan de ser comparables.

No se usa config.PARAMS a propósito: cada uno puede tenerlo cambiado en su config_local.py.
"""

ENTORNO = {"id": "FrozenLake-v1", "map_name": "8x8", "is_slippery": False}
PASOS_OPTIMOS = 14              # camino más corto del 8x8, para dibujarlo como referencia
SEMILLAS = [42]                 # con varias, las gráficas muestran la media y su desviación
EPISODIOS_EVALUACION = 100      # sin explorar, al terminar de entrenar

BASE = {
    "episodios": 5000,
    "politica": "epsilon_greedy",
    "alpha": 0.1,
    "gamma": 0.95,
    "eps_inicial": 1.0,
    "eps_min": 0.1,
    "eps_decaimiento": 0.999,
    "tau": 0.01,                # en FrozenLake Q < 1, así que τ tiene que ser pequeño
}

# Acordado en el grupo: en cada algoritmo solo se prueban γ, τ y la política. El resto vale lo mismo para todos
FIJOS = ["episodios", "alpha", "eps_inicial", "eps_min", "eps_decaimiento"]

# Las dos pruebas que justifican esos valores en la memoria (apartados "Tasa de Aprendizaje" y
# "Decaimiento de Epsilon"), cada una con un solo algoritmo:  python experimentos/lanzar.py generales
GENERALES = {
    "sarsa":     {"alpha": [1.0, 0.5, 0.1]},
    "qlearning": {"eps_decaimiento": [0.9, 0.999, 0.9999]},
}
