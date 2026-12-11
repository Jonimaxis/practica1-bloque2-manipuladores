# Resumen: SARSA en la Práctica 1 (Bloque II, Manipuladores)

Contexto para seguir trabajando desde cero. Fecha: 9 de diciembre de 2026.

## 1. Objetivo

- **Práctica** (`../Práctica 1 - Proyecto RL.pdf`): implementar y comparar Monte Carlo, SARSA y
  Q-Learning, con las políticas greedy, ε-greedy y softmax, **sobre el entorno elegido**.
  Hay que analizar α, γ, ε y τ, registrar métricas (tasa de éxito, episodios hasta convergencia,
  recompensa media, estabilidad, causas de fin de episodio) y justificar el algoritmo, la política
  y los parámetros elegidos.
  - Entregables: una memoria (100 % de la nota) y el código en `.py` y `.ipynb`.
  - FrozenLake 4x4 determinista es la fase previa recomendada; **no se entrega**.
- **Grupo**: 3 personas. Entorno elegido: **LunarLander**. Cada uno implementa un algoritmo.
- **Mi parte (Mario)**: **SARSA**. Primero se prueba en FrozenLake y después en LunarLander.
- **Por qué se rehace todo**: la primera versión del repo la generó un LLM entera. Ahora cada uno
  implementa su parte y tiene que **saber explicarla**.

## 2. Estado del proyecto

- **GitHub**: https://github.com/Jonimaxis/practica1-bloque2-manipuladores, rama `main`, último
  commit `0329860`. Mi carpeta local está igual que GitHub, sin cambios pendientes.
- **Forma de trabajar acordada**: todos en `main`, sin ramas (el README todavía dice "cada uno en su rama").
- **Estructura del repo** (la montó Tomas):

| Archivo | Contenido | Estado |
|---|---|---|
| `main.py` | Punto de entrada: entrena, evalúa, guarda y muestra al agente | Hecho |
| `config.py` | Todos los parámetros, comunes a todos los algoritmos | Hecho |
| `entornos.py` | Crea FrozenLake y LunarLander. **Bloquea los tabulares en LunarLander** | Hecho |
| `politicas.py` | greedy, ε-greedy, softmax, `actualizar_epsilon` (ε·δ con mínimo) | Hecho (Tomas) |
| `graficas.py`, `resultados.py`, `comparar.py` | Gráficas; cada ejecución se guarda en `resultados/<fecha>_.../`; comparar ejecuciones | Hecho (Tomas) |
| `algoritmos/sarsa.py` | SARSA tabular | **Hecho (Mario)** |
| `algoritmos/discretizador.py` | LunarLander continuo → estado entero | Subido, **ya no se usa** |
| `algoritmos/montecarlo.py`, `qlearning.py`, `dqn.py` | Resto de algoritmos | Sin implementar |

- **Contrato de los algoritmos** (`algoritmos/__init__.py`):

```python
def entrenar(env, params, rng):
    ...
    return politica, historial
# politica(estado) -> acción greedy aprendida
# historial = {"recompensa": [...], "pasos": [...], "epsilon": [...]}   (+ "Q" en los tabulares)
```

- **Uso**:

```bash
conda activate rl_practicas    # OJO: el README dice "manipuladores", pero ese entorno no existe en este PC
python main.py --algoritmo sarsa --entorno frozenlake --politica epsilon_greedy
python comparar.py resultados/*frozenlake*
```

  `main.py` solo acepta desde la terminal entorno, algoritmo, política, episodios, semilla,
  `--etiqueta` y `--no-ver`. Para cambiar α, γ, ε o τ hay que editar `config.py`.

## 3. SARSA: decisiones y por qué (`algoritmos/sarsa.py`)

Regla de actualización:

    Q(s,a) ← Q(s,a) + α · [ r + γ·Q(s',a') − Q(s,a) ]

Es **on-policy**: `a'` es la acción que el agente va a tomar de verdad en `s'`, elegida con la misma
política que explora. Por eso aprende el valor de su propia política, exploración incluida, y es más
prudente que Q-Learning, que usa `max_a' Q(s',a')`.

| Decisión | Por qué |
|---|---|
| Elegir `a'` **antes** de actualizar, y ejecutar en el paso siguiente esa misma `a'` | Es lo que hace a SARSA on-policy |
| Si `terminado`, objetivo = `r` | Un estado terminal (meta, agujero, choque) no tiene futuro: su valor es 0 |
| Si `truncado` (límite de pasos), se sigue usando `r + γ·Q(s',a')` | Cortar por tiempo no es un estado terminal real; tratarlo como tal falsearía Q |
| Q empieza a 0 | Lo da el esqueleto del grupo |
| ε baja una vez por episodio con `actualizar_epsilon`; en softmax se usa `params["tau"]` fijo | Es lo que ofrece `politicas.py`; `config.py` no tiene decaimiento de τ |
| El historial guarda `epsilon` (o τ), `delta_q` (\|ΔQ\| medio por paso) y `Q` | `delta_q` sirve para medir la convergencia de la función de valor, que pide el enunciado; `Q`, para dibujar la política aprendida |
| `politica` es greedy sobre Q (desempates al azar) | Lo pide el contrato: la evaluación se hace sin explorar |

Núcleo del bucle:

```python
accion = elegir(Q[estado], rng, parametro)
while not (terminado or truncado):
    estado_sig, recompensa, terminado, truncado, _ = env.step(accion)
    if terminado:
        objetivo = recompensa
    else:
        accion_sig = elegir(Q[estado_sig], rng, parametro)
        objetivo = recompensa + gamma * Q[estado_sig, accion_sig]
    Q[estado, accion] += alpha * (objetivo - Q[estado, accion])
    if not terminado:
        estado, accion = estado_sig, accion_sig
```

## 4. Datos clave

- **FrozenLake 4x4 determinista**, con `config.py` por defecto (2000 episodios, α=0.1, γ=0.95,
  ε de 1 a 0.1): **100 % de éxito en 6 pasos**, que es el óptimo. Comprobado con ε-greedy, softmax y greedy.
- **FrozenLake resbaladizo** (en la versión independiente, ya borrada; 20 000 episodios, 3 semillas):
  ε-greedy 73 % de éxito, softmax 72 %, greedy con Q0=0 solo 7 %, greedy con Q0=1 un 75 % (el óptimo ronda el 74 %).
  Con γ=0.9 baja al 47 %. Con ε-greedy y softmax, SARSA aprende la ruta prudente, lejos de los agujeros.
- **LunarLander discretizado** (2 916 estados, 10 000 episodios, 3 semillas). **Descartado**, pero son datos reales:

| Configuración | Recompensa media (evaluación greedy) | Éxito (≥200) |
|---|---|---|
| γ=0.99, ε 1→0.01 (δ=0.9995) | 143 ± 9 | 27 % |
| Igual, pero política greedy | 131 ± 14 | 25 % |
| γ=0.99, ε 1→0.05 (δ=0.9995), α=0.1 | 125 ± 8 | 31 % |
| `config.py` actual (γ=0.95, ε mín. 0.1, δ=0.999) | −23 | 11 % |
| 16 384 estados | 40 ± 30 | 7 % |
| softmax τ=1 | −656 | 6 % |

  - **Lecturas**: SARSA con tabla aprende, pero **no resuelve** LunarLander (se resuelve con ≥ 200).
    γ alto y ε mínimo bajo ayudan. Más estados es peor con 10 000 episodios.
    Softmax entrena bien (+87) pero se hunde al evaluarlo sin azar.
  - Cada entrenamiento tardó unos 7 minutos. Los datos se han borrado; solo quedan las cifras de esta tabla.

## 5. Decisión del grupo: **no se discretiza**

- LunarLander tiene una observación continua de 8 valores: x, y, vx, vy, ángulo, velocidad angular y
  contacto de las dos patas.
- SARSA tabular necesita un estado entero (`env.observation_space.n`). **Sin discretizar no puede
  funcionar en LunarLander tal como está.** Hoy `entornos.py` lo bloquea con un aviso.
- Para usar SARSA en LunarLander sin discretizar hay que **aproximar Q con una función**:
  - **Lineal**: `q(s,a) = w_a · φ(s)`. Necesita características φ no lineales (cuadrados, productos,
    Fourier...). La actualización es `w_a ← w_a + α·[r + γ·q(s',a') − q(s,a)]·φ(s)`.
  - **Red neuronal (Deep SARSA)**: como DQN, pero con `q(s',a')` en vez del máximo.
  - Es el equivalente a lo que DQN hace con Q-Learning.

## 6. Archivos y restos de la sesión

- **`algoritmos/sarsa.py`** (en GitHub): mi implementación, comentada.
- **`algoritmos/discretizador.py`** (en GitHub): ya no tiene uso. Conviene borrarlo, o avisar al grupo antes.
- **`git stash@{0}`** (solo en este PC): la conexión de SARSA con LunarLander discretizado y los scripts
  `probar_sarsa.py` (pruebas en paralelo con varias semillas) y `ver_agente.py` (ver jugar a un agente
  guardado). Se recupera con `git stash pop`. Si no hace falta: `git stash drop`.
- **`resultados/`**: borrado para empezar limpio. Se vuelve a crear al ejecutar `main.py`.

## 7. Tareas pendientes

1. **Entender `sarsa.py` línea a línea** hasta poder explicarlo sin mirar. Era el objetivo de rehacer
   la práctica y todavía no se ha repasado.
2. **Decidir con el grupo cómo entra SARSA en LunarLander** sin discretizar (ver dudas).
3. Si se aproxima: implementar SARSA con aproximación (p. ej. `algoritmos/sarsa_lineal.py` o
   `sarsa_red.py`), añadirlo a `--algoritmo` en `main.py` y quitar el bloqueo de `entornos.py` para ese caso.
4. Experimentos de SARSA para la memoria: políticas (greedy, ε-greedy, softmax) y barridos de α, γ, ε y τ,
   con varias semillas.
5. Borrar `algoritmos/discretizador.py`.
6. Cosas comunes del grupo:
   - `config.py` tiene un único `PARAMS` para los dos entornos, y LunarLander necesita otros valores (γ≈0.99).
   - No hay decaimiento de τ.
   - Hay que hacer el `.ipynb` y la memoria.

## 8. Próximos pasos propuestos

1. Repasar `sarsa.py` y comprobar en FrozenLake el efecto de cada política y de α, γ y ε.
2. Cerrar con el grupo la duda de la sección 9.
3. Según lo que decidáis: SARSA con aproximación lineal, que es lo más sencillo de explicar.
   Probarlo primero en FrozenLake, que con one-hot equivale a la tabla, y después en LunarLander.

## 9. Dudas abiertas

- **Sin discretizar, ¿SARSA tiene que funcionar en LunarLander?**
  - Si en LunarLander solo va DQN, SARSA se queda en FrozenLake, que no se entrega. El enunciado pide
    comparar los algoritmos sobre el entorno elegido. **Conviene confirmarlo con el profesor.**
  - Si tiene que funcionar, ¿aproximación lineal o red neuronal? ¿Lo harán también Monte Carlo y Q-Learning?
- **¿Parámetros separados por entorno en `config.py`?** FrozenLake y LunarLander necesitan γ y ε distintos.
- **¿Qué se hace con el discretizador?** ¿Se borra o se deja? Las cifras de la sección 4 podrían servir
  en la memoria para justificar por qué no se discretiza.
