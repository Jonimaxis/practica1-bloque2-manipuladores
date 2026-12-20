# Cómo hacer los experimentos y las gráficas de la memoria

```
valores/<algoritmo>.py  →  lanzar.py  →  datos/*.npz  →  graficar.py  →  figuras/
   (cada uno el suyo)      (entrena)     (se suben)      (común)         (.png y .tex)
```

Los comandos se lanzan desde la carpeta principal del proyecto.

1. **Prueba** con la ventana hasta tener claros los valores: `python experimentos/interfaz.py`
2. **Apunta** tus valores en `valores/<algoritmo>.py`: qué se prueba y, en `FINAL`, la configuración elegida.
3. **Entrena**: `python experimentos/lanzar.py qlearning` (o solo uno: `python experimentos/lanzar.py qlearning gamma`).
4. **Dibuja**: `python experimentos/graficar.py`. No entrena nada y usa los datos de todos.
5. **Sube** tu archivo de `valores/` y tus `datos/<algoritmo>_*.npz`.

## Para que todo sea comparable
- **En cada algoritmo solo se prueban γ, τ y la política.** Lo demás está fijado para todos: α = 0,1, ε de 1 a 0,1 con
  decaimiento 0,999, 5000 episodios y semilla 42. Las dos pruebas de α y del decaimiento
  que justifican esos valores en la memoria (α con SARSA, decaimiento con Q-Learning) se lanzan con
  `python experimentos/lanzar.py generales`.
- `valores/comun.py` tiene el mapa, la semilla, los episodios y los valores de partida. **Si se cambia, hay
  que relanzar los experimentos de todos.** `graficar.py` avisa si algún dato se entrenó con otras condiciones.
- El estilo está solo en `graficar.py`. No hagáis gráficas aparte: si falta algo, se añade ahí para todos.
- `comparativa_algoritmos` usa el `FINAL` de cada uno. Solo es justa cuando **todos** han ajustado el suyo.

## Métricas (iguales para todos)
| | |
|---|---|
| Primera meta | Primer episodio que llega a la meta |
| Convergencia | Episodio en que la tasa de éxito ha hecho el 90 % de su mejora (`--` si no aprende) |
| Éxito / pasos finales | Media del último 10 % del entrenamiento, todavía explorando |
| Éxito / pasos eval. | 100 episodios sin explorar, al terminar |

## Otro algoritmo
Crea `valores/<nombre>.py` copiando uno de los que hay. El algoritmo tiene que cumplir el contrato de
`algoritmos/__init__.py`. Para usar las tablas en LaTeX hacen falta `booktabs` y `float`, que la memoria ya carga.
