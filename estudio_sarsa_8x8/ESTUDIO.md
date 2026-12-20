# SARSA en FrozenLake 8x8 (sin resbalar)

Se ajusta **un parámetro cada vez**: se prueba, se elige, se fija y se pasa al siguiente. Siempre con la
semilla 42 y 5000 episodios. Para repetirlo todo: `python estudio_sarsa.py` (poco más de un minuto).
Todas las tablas están en `tablas.txt`.

**Configuración final:** α = 0,1 · γ = 0,95 · ε de 1 a 0,01 con decaimiento 0,995 · ε-greedy.
Resultado: 100 % de éxito sin explorar, por el camino más corto (14 pasos), convergencia en el episodio 862
(con la configuración de partida, en el 2001).

## El entorno y su dificultad
64 casillas, 4 acciones, 10 agujeros. Solo hay premio (+1) al llegar a la meta; caer en un agujero da 0, igual
que cualquier otro paso. La dificultad es la **recompensa escasa**: hasta pisar la meta por primera vez
(episodio 149) Q es todo ceros y el agente se mueve al azar. Un episodio termina en la meta, en un agujero
o a los 100 pasos.

## 1. α (tasa de aprendizaje) → 0,1
![](1_alpha.png)

| α | Éxito entrenando (final) | Pasos (final) | Oscilación | Paradas con 100 % en evaluación |
|---|---|---|---|---|
| 0,05 | 89 % | 15,3 | 0,035 | 11 de 11 |
| **0,1** | 91 % | 16,0 | 0,034 | 11 de 11 |
| 0,3 | 92 % | 18,6 | 0,044 | 7 de 11 |
| 0,5 | 92 % | 21,4 | 0,063 | 8 de 11 |
| 1 | 2 % | 39,0 | 0,070 | 0 de 11 |

- **α = 1 no aprende:** cada paso sustituye del todo el valor anterior, así que una acción exploratoria mala
  borra el camino aprendido.
- **α = 0,3 y 0,5 aprenden, pero son inestables.** En la evaluación final 0,3 saca 0 %, pero es mala suerte del
  momento: la tabla quedó con el agente chocando contra una pared. Por eso la última columna repite la
  evaluación parando cada 100 episodios entre el 4000 y el 5000.
- **0,05 y 0,1 empatan.** Se elige 0,1, que es el valor común del grupo.

## 2. γ (factor de descuento) → 0,95
![](2_gamma.png)
![](2_gamma_mapas.png)

| γ | V(inicio) | Éxito entrenando (final) | Pasos (final) |
|---|---|---|---|
| 0,5 | 0,0001 | 90 % | 15,2 |
| 0,8 | 0,0342 | 89 % | 15,1 |
| **0,95** | 0,3794 | 91 % | 16,0 |
| 0,99 | 0,6329 | 82 % | 22,0 |

- **El miope (0,5) casi no ve el premio desde la salida** (0,0001), y aun así llega. Sin resbalar y con un único
  premio basta con que la acción buena valga un poco más que las otras, aunque la diferencia sea mínima.
- **Con 0,99 casi no penaliza dar rodeos:** las acciones valen casi lo mismo, se confunden, y los pasos se
  disparan a ratos.
- 0,5, 0,8 y 0,95 **empatan en la tabla**. Se elige 0,95 porque el valor llega con claridad hasta la salida (se
  ve en los mapas). Con softmax esto importa, porque decide según las diferencias entre valores.

## 3. Decaimiento de ε → 0,995
![](3_eps_decaimiento.png)

| Decaimiento | Convergencia | Éxito en todo el entrenamiento |
|---|---|---|
| **0,995** | 869 | 78 % |
| 0,999 | 2001 | 63 % |
| 0,9995 | 3212 | 54 % |

Es el parámetro que más acelera el aprendizaje. Con ε alto, aunque ya conozca el camino, en 14 pasos seguidos
es fácil que una acción al azar lo tire a un agujero. El riesgo de bajar ε deprisa es dejar de explorar antes
de encontrar la meta; aquí no pasa, porque mientras Q es todo ceros los empates se deshacen al azar.

## 4. ε mínimo → 0,01
![](4_eps_min.png)

| ε mínimo | Éxito entrenando (final) | Pasos (final) |
|---|---|---|
| **0,01** | 99 % | 14,1 |
| 0,05 | 96 % | 14,9 |
| 0,1 | 93 % | 16,0 |

La convergencia es la misma (862-869): solo cambia cuánto se equivoca al final por explorar. El entorno
no cambia, así que seguir explorando mucho no aporta nada. Ojo: con ε mínimo 0,1 nunca "solo explota".

## 5. τ (temperatura de softmax) → 0,01
![](5_tau.png)

| τ | Convergencia | Éxito entrenando (final) | Pasos (final) |
|---|---|---|---|
| **0,01** | 1579 | 100 % | 14,0 |
| 0,05 | 2446 | 100 % | 14,0 |
| 0,1 | 2895 | 100 % | 22,4 |
| 0,5 y 1 | nunca | 0 % | 32 |

τ tiene que ir en la escala de Q, que aquí es menor que 1. Con 0,5 o 1 las cuatro acciones salen casi igual
de probables y el agente se mueve al azar durante todo el entrenamiento.

**¿Por qué con τ = 0,1 los pasos vuelven a subir después de aprender?** (duda de `notas.ipynb`). Al principio
solo tiene valor la acción buena. Después las demás también aprenden el suyo, y es parecido, porque dar un
rodeo solo cuesta un par de pasos. En la salida, las cuatro acciones acaban con probabilidades de entre 0,18
y 0,34: sigue llegando a la meta, pero dando vueltas (apartado 9 de `tablas.txt`).

Con un Q-Learning de prueba en el 4x4 pasa lo mismo: la probabilidad de la mejor acción en la salida baja de
1,00 a 0,42. También se entiende la otra duda, por qué τ = 0,5 da más pasos (20) que τ = 1 (12): con 0,5 llega
a la meta o esquiva los agujeros más veces, y **más pasos significa sobrevivir más**. (Esa prueba se hizo aparte;
no la genera `estudio_sarsa.py`.)

## 6. Política → ε-greedy
![](6_politica.png)

| Política | 1ª meta | Convergencia | Éxito en todo el entrenamiento | Éxito final |
|---|---|---|---|---|
| greedy | 611 | 930 | 83 % | 100 % |
| **ε-greedy** | 149 | 862 | 84 % | 99 % |
| softmax | 523 | 1579 | 71 % | 100 % |

Las tres resuelven el problema. **Greedy empata con ε-greedy** porque, mientras Q es todo ceros, también se
mueve al azar, y en un entorno sin azar el primer camino que encuentra siempre funciona. Se elige ε-greedy
porque converge igual de rápido y sigue explorando, así que puede corregir un camino malo; greedy no tiene esa
garantía. Softmax es la más lenta.

## 7. SARSA y Monte Carlo
![](7_algoritmos.png)
![](8_tablas_q.png)

| Algoritmo | 1ª meta | Convergencia | Pasos en evaluación |
|---|---|---|---|
| SARSA | 149 | 862 | 14 (óptimo) |
| Monte Carlo | 149 | 556 | 16 |

- **Monte Carlo aprende antes.** Tras la primera meta reparte el premio por todo el recorrido (53 valores de Q,
  en 24 casillas). SARSA solo actualiza **1**, la casilla anterior a la meta, y necesita volver a pasar para
  que el valor retroceda casilla a casilla. Por eso tarda unos 700 episodios en despegar.
- **SARSA encuentra un camino mejor.** Monte Carlo se queda en 16 pasos: hace la media de todos los retornos,
  también los malos del principio, y le cuesta corregir la primera ruta que encontró.
- **Falta Q-Learning**: hay que lanzarlo con esta misma configuración.

## ¿Cuánto depende de la semilla?
Comprobación con otras 8 semillas (0-7), configuración final:

| | Éxito | Pasos | Convergencia |
|---|---|---|---|
| greedy | 100 % | 14,2 ± 0,7 | 1140 ± 850 |
| ε-greedy | 100 % | 14,8 ± 1,0 | 1350 ± 417 |
| softmax | 100 % | 14,0 ± 0,0 | 1956 ± 529 |
| Monte Carlo | 100 % | 15,8 ± 1,2 | 962 ± 402 |

- **Se mantiene:** todas aprenden siempre, softmax es de media la más lenta y Monte Carlo de media converge
  antes que SARSA, con un camino algo más largo.
- **No se puede afirmar** que ε-greedy sea más rápida que greedy, ni que SARSA dé siempre con los 14 pasos: eso
  depende de la semilla.
