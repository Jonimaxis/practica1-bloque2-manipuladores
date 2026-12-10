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
| `graficas.py` | Gráficas comunes: curva de aprendizaje, tabla Q y comparativas | estructura |
| `resultados.py` | Guarda cada ejecución (config + datos) y la vuelve a cargar | estructura |
| `comparar.py` | Compara ejecuciones guardadas (no entrena) | estructura |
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

Los tabulares añaden además `historial["Q"] = Q` para que se dibuje y se guarde la tabla Q.

## Uso

```bash
conda activate manipuladores
pip install -r requirements.txt
python main.py                                          # lo que diga config.py
python main.py --algoritmo sarsa --entorno frozenlake   # sobrescribir desde la terminal
python main.py --algoritmo qlearning --politica softmax --episodios 5000
python main.py --entorno lunarlander --algoritmo dqn
python main.py --no-ver                                 # sin la ventana final
python main.py --etiqueta gamma05                       # nombre para reconocerla al comparar
```

**Configuración personal:** `config.py` es compartido; no lo cambiéis para vuestras pruebas. Cread un
`config_local.py` (git lo ignora) con solo lo que queráis cambiar, p. ej.:

```python
ALGORITMO = "qlearning"
PARAMS["gamma"] = 0.5
```

## Resultados y comparaciones

Cada ejecución de `main.py` se guarda en su propia carpeta y nunca sobrescribe a otra:

```
resultados/20261204-121814_frozenlake_qlearning_epsilon_greedy[_etiqueta]/
    config.json            entorno, algoritmo, política, semilla, TODOS los parámetros y resultado de la evaluación
    datos.npz              historial del entrenamiento (+ tabla Q) y recompensas de la evaluación
    curva_aprendizaje.png  recompensa, pasos y ε por episodio
    tabla_q.png            (FrozenLake) política aprendida sobre el mapa y tabla Q
```

Para comparar (p. ej. cambiar `gamma` en `config.py`, ejecutar, volver a cambiarlo y ejecutar otra vez):

```bash
python comparar.py                                   # todas las ejecuciones guardadas
python comparar.py resultados/*frozenlake*           # solo las de FrozenLake
python comparar.py resultados/*qlearning* resultados/*sarsa*
```

Imprime una tabla y guarda en `resultados/comparativas/` las curvas superpuestas y la evaluación
(recompensa media y % de éxito). En la leyenda solo salen los parámetros que cambian entre ellas.

Al terminar el entrenamiento se abre una ventana con el agente jugando `EPISODIOS_VISUALES`
episodios con lo que ha aprendido (se configura con `VER_AGENTE` en `config.py`).

## Forma de trabajar

1. Cada uno en su rama: `git checkout -b sarsa`
2. Probar primero en `frozenlake` (la solución óptima son 6 pasos); DQN, además, en `lunarlander`.
3. Cuando funcione: `git push -u origin sarsa` y abrir un pull request a `main`.
