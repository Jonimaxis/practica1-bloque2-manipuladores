# Práctica 1 — Bloque II Manipuladores: Aprendizaje por Refuerzo

Monte Carlo, SARSA, Q-Learning y DQN, primero en **FrozenLake 4x4** (determinista) y después en
**LunarLander**. LunarLander tiene observaciones continuas, así que ahí solo se usa DQN (los tabulares
necesitan estados discretos).

## Estructura

| Archivo | Qué contiene | Responsable |
|---|---|---|
| `main.py` | Punto de entrada: entrena, evalúa y dibuja | estructura |
| `config.py` | Todos los parámetros (solo datos) | estructura |
| `entornos.py` | Creación de entornos (y aviso si se combina un tabular con LunarLander) | estructura |
| `politicas.py` | Greedy, ε-greedy, softmax y decaimiento de ε (compartidas) | estructura |
| `graficas.py` | Gráficas comunes a todos los algoritmos | estructura / todos |
| `algoritmos/montecarlo.py` | Monte Carlo (versión del temario) | ______ |
| `algoritmos/sarsa.py` | SARSA | ______ |
| `algoritmos/qlearning.py` | Q-Learning | ______ |
| `algoritmos/dqn.py` | DQN | ______ |

## Contrato de los algoritmos

Todos los archivos de `algoritmos/` tienen la misma función (detalles en `algoritmos/__init__.py`):

```python
def entrenar(env, params, rng):
    ...
    return politica, historial   # politica(estado) -> acción;  historial = {"recompensa", "pasos", "epsilon"}
```

## Uso

```bash
conda activate manipuladores
pip install -r requirements.txt
python main.py                                          # lo que diga config.py
python main.py --algoritmo sarsa --entorno frozenlake   # sobrescribir desde la terminal
python main.py --algoritmo qlearning --politica softmax --episodios 5000
python main.py --entorno lunarlander --algoritmo dqn
python main.py --no-ver                                 # sin la ventana final
```

Al terminar el entrenamiento se abre una ventana con el agente jugando `EPISODIOS_VISUALES`
episodios con lo que ha aprendido (se configura con `VER_AGENTE` en `config.py`).

## Forma de trabajar

1. Cada uno en su rama: `git checkout -b sarsa`
2. Probar primero en `frozenlake` (la solución óptima son 6 pasos); DQN, además, en `lunarlander`.
3. Cuando funcione: `git push -u origin sarsa` y abrir un pull request a `main`.
