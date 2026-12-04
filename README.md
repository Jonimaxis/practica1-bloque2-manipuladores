# Práctica 1 — Bloque II Manipuladores: Aprendizaje por Refuerzo

Comparativa de **Monte Carlo**, **SARSA**, **Q-Learning** y **DQN** con políticas **greedy**,
**ε-greedy** y **softmax**:

1. **FrozenLake 4x4** (determinista y resbaladizo): validación de los 4 algoritmos en un entorno
   pequeño donde se conoce la solución.
2. **LunarLander-v3** (entorno elegido): observación continua de 8 valores y 4 acciones discretas.
   DQN usa la observación continua directamente; los tres métodos tabulares solo pueden aplicarse
   discretizándola.

## Estructura

| Archivo | Qué contiene |
|---|---|
| `config.py` | **Todos los parámetros**: entornos, discretizaciones, α, γ, ε, τ, parámetros de DQN, episodios, semillas, experimentos y agente final. Es el único archivo que hay que tocar para experimentar. |
| `entorno.py` | Creación de los entornos y adaptación de la observación: `DiscretizadorLunar` (tabulares), observación continua (DQN en LunarLander), one-hot (DQN en FrozenLake). Detección de la causa de fin de episodio. |
| `politicas.py` | Greedy, ε-greedy, softmax y decaimiento lineal/exponencial de ε y τ con valor mínimo. |
| `algoritmos.py` | Monte Carlo (versión del temario: every-visit, Q = media de los retornos), SARSA y Q-Learning tabulares + evaluación greedy. |
| `dqn.py` | DQN en numpy: red neuronal (ReLU + Adam), memoria de repetición y red objetivo. |
| `experimentos.py` | Lanza los experimentos de `config.EXPERIMENTOS` en paralelo y los guarda en `resultados/cache` (caché). |
| `graficas.py` | Tablas resumen y gráficas (curvas de aprendizaje, convergencia de Q, estados terminales, política aprendida, trayectorias). |
| `frozenlake.py` | Fase 1: análisis completo en FrozenLake (determinista y resbaladizo). |
| `lunarlander.py` | Fase 2: análisis completo en LunarLander (comparativa, barridos de parámetros, agente final). |
| `resultados/<entorno>/` | Tablas en Markdown (`tablas/`) y figuras (`figuras/`). |

## Uso

```bash
conda activate manipuladores
python frozenlake.py                               # fase 1 (segundos)
python experimentos.py lunarlander                 # entrena todo lo de LunarLander en paralelo (largo)
python experimentos.py lunarlander alpha gamma     # ...o solo algunos experimentos
python lunarlander.py                              # fase 2: tablas y figuras (lee la caché)
```

Si cambias un parámetro en `config.py`, solo se re-entrenan las configuraciones afectadas (la caché
usa un hash de los parámetros). `REENTRENAR = True` fuerza a entrenarlo todo de nuevo.
`MOSTRAR_FIGURAS = False` guarda las figuras sin abrir ventanas; `MOSTRAR_DEMO = True` muestra
al agente final aterrizando.

## Dependencias
`gymnasium[box2d]`, `numpy`, `matplotlib`.
