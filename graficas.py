"""
graficas.py — Métricas resumen y gráficas para analizar el aprendizaje.

Todas las funciones reciben el diccionario que devuelve experimentos.ejecutar_experimento():
    {nombre_config: [resultado_semilla_1, resultado_semilla_2, ...]}
y dibujan la media entre semillas (línea) ± desviación típica (sombreado).

Antes de usarlas hay que indicar el entorno con usar_entorno("frozenlake" | ... | "lunarlander"):
así se toman sus umbrales, nombres de causas terminales y carpeta de salida.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

import config
from entorno import CAUSAS as CAUSAS_POR_ENTORNO
from entorno import VARIABLES

NOMBRES_ACCIONES = ["nada", "motor izq.", "motor principal", "motor der."]
COLORES_CAUSAS = ["tab:green", "tab:red", "tab:orange", "tab:gray"]

# Ajustes del entorno activo (los rellena usar_entorno)
ENTORNO = "lunarlander"
VENTANA_MEDIA = UMBRAL_EXITO = UMBRAL_CONVERGENCIA = None
CAUSAS = {}


def usar_entorno(entorno):
    """Selecciona el entorno cuyos umbrales, causas y carpeta de resultados se usan en las gráficas."""
    global ENTORNO, VENTANA_MEDIA, UMBRAL_EXITO, UMBRAL_CONVERGENCIA, CAUSAS
    cfg = config.ENTORNOS[entorno]
    ENTORNO = entorno
    VENTANA_MEDIA, UMBRAL_EXITO, UMBRAL_CONVERGENCIA = cfg["ventana"], cfg["umbral_exito"], cfg["umbral_convergencia"]
    CAUSAS = CAUSAS_POR_ENTORNO[entorno]


usar_entorno(ENTORNO)


# ---------------------------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------------------------
def media_movil(x, w=None):
    w = w or VENTANA_MEDIA
    x = np.asarray(x, float)
    validos = ~np.isnan(x)                        # ignora los NaN (p. ej. DQN antes de empezar a entrenar)
    c = np.cumsum(np.insert(np.where(validos, x, 0.0), 0, 0.0))
    n = np.cumsum(np.insert(validos.astype(float), 0, 0.0))
    i = np.arange(len(x))
    j = np.maximum(0, i + 1 - w)                  # ventana creciente al principio
    with np.errstate(invalid="ignore", divide="ignore"):
        return (c[i + 1] - c[j]) / (n[i + 1] - n[j])


def _apilar(runs, clave, suavizar=True):
    datos = np.array([media_movil(r["metricas"][clave]) if suavizar else r["metricas"][clave] for r in runs])
    return datos.mean(0), datos.std(0)


def guardar(fig, nombre):
    carpeta = os.path.join(config.CARPETA_RESULTADOS, ENTORNO, "figuras")
    os.makedirs(carpeta, exist_ok=True)
    fig.savefig(os.path.join(carpeta, f"{nombre}.png"), dpi=130, bbox_inches="tight")


def episodios_hasta_convergencia(recompensas, umbral=None, w=None):
    """1er episodio en el que la media móvil (ventana completa) alcanza el umbral (np.nan si nunca)."""
    umbral = UMBRAL_CONVERGENCIA if umbral is None else umbral
    w = w or VENTANA_MEDIA
    mm = media_movil(recompensas, w)
    idx = np.flatnonzero(mm >= umbral)
    idx = idx[idx >= w - 1]                       # solo con la ventana completa (evita falsos positivos al inicio)
    return float(idx[0] + 1) if len(idx) else np.nan


# ---------------------------------------------------------------------------------------------
# Tabla resumen
# ---------------------------------------------------------------------------------------------
def tabla_resumen(resultados, fraccion_final=0.1):
    """
    Una fila por configuración (media ± std entre semillas):
      - entrenamiento: recompensa media del último 10 % de episodios, % que acaba bien (meta / aterrizaje)
      - política greedy final (última evaluación): recompensa media y tasa de éxito (≥200)
      - episodios hasta convergencia y estabilidad (std de la recompensa en los últimos episodios)
    """
    filas = []
    for nombre, runs in resultados.items():
        f = {"config": nombre}
        ultimos = max(1, int(fraccion_final * len(runs[0]["metricas"]["recompensa"])))
        rec_fin = [r["metricas"]["recompensa"][-ultimos:].mean() for r in runs]
        aterr = [np.mean(r["metricas"]["causa"][-ultimos:] == 0) for r in runs]
        ev = [r["evals"]["media"][-1] for r in runs]
        ex = [r["evals"]["exito"][-1] for r in runs]
        conv = [episodios_hasta_convergencia(r["metricas"]["recompensa"]) for r in runs]
        estab = [r["metricas"]["recompensa"][-ultimos:].std() for r in runs]
        f["rec_entreno"] = (np.mean(rec_fin), np.std(rec_fin))
        f["aterrizajes_%"] = 100 * np.mean(aterr)
        f["rec_greedy"] = (np.mean(ev), np.std(ev))
        f["exito_greedy_%"] = 100 * np.mean(ex)
        f["conv_ep"] = (np.nanmean(conv) if not np.all(np.isnan(conv)) else np.nan,
                        int(np.sum(~np.isnan(conv))))
        f["estabilidad_std"] = np.mean(estab)
        f["tiempo_s"] = np.mean([r["tiempo"] for r in runs])
        filas.append(f)
    return filas


def imprimir_tabla(filas, titulo="", archivo=None):
    n_sem = len(config.SEMILLAS)
    cab = (f"| Configuración | Recompensa entreno (últ. 10 %) | % {CAUSAS[0]} | Recompensa greedy | "
           f"% éxito greedy (≥{UMBRAL_EXITO}) | Ep. convergencia (MA≥{UMBRAL_CONVERGENCIA}) | "
           f"Std recompensa | Tiempo (s) |")
    lineas = [f"### {titulo}" if titulo else "", "", cab, "|" + "---|" * 8]
    for f in filas:
        conv, n_ok = f["conv_ep"]
        conv_txt = "nunca" if n_ok == 0 else f"{conv:.0f} ({n_ok}/{n_sem})"
        lineas.append(
            f"| {f['config']} | {f['rec_entreno'][0]:.1f} ± {f['rec_entreno'][1]:.1f} | {f['aterrizajes_%']:.0f} | "
            f"{f['rec_greedy'][0]:.1f} ± {f['rec_greedy'][1]:.1f} | {f['exito_greedy_%']:.0f} | {conv_txt} | "
            f"{f['estabilidad_std']:.1f} | {f['tiempo_s']:.0f} |")
    texto = "\n".join(lineas)
    print(texto)
    if archivo:
        carpeta = os.path.join(config.CARPETA_RESULTADOS, ENTORNO, "tablas")
        os.makedirs(carpeta, exist_ok=True)
        with open(os.path.join(carpeta, f"{archivo}.md"), "w") as fh:
            fh.write(texto + "\n")
    return texto


# ---------------------------------------------------------------------------------------------
# Curvas de aprendizaje y convergencia
# ---------------------------------------------------------------------------------------------
def curvas_aprendizaje(resultados, titulo, nombre_archivo=None, mostrar_exploracion=True):
    """
    (1) recompensa por episodio durante el entrenamiento (media móvil)
    (2) recompensa de la política greedy en las evaluaciones periódicas
    (3) tasa de éxito de la política greedy
    (4) parámetro de exploración (ε o τ) a lo largo del entrenamiento
    """
    n_pan = 4 if mostrar_exploracion else 3
    fig, ax = plt.subplots(1, n_pan, figsize=(5 * n_pan, 4))
    for nombre, runs in resultados.items():
        mu, sd = _apilar(runs, "recompensa")
        x = np.arange(1, len(mu) + 1)
        l, = ax[0].plot(x, mu, label=nombre, lw=1.3)
        ax[0].fill_between(x, mu - sd, mu + sd, color=l.get_color(), alpha=0.15)

        ep = runs[0]["evals"]["episodio"]
        ev = np.array([r["evals"]["media"] for r in runs])
        ax[1].errorbar(ep, ev.mean(0), yerr=ev.std(0), color=l.get_color(), marker="o", ms=3, capsize=2, lw=1.2)
        ex = np.array([r["evals"]["exito"] for r in runs]) * 100
        ax[2].plot(ep, ex.mean(0), color=l.get_color(), marker="o", ms=3, lw=1.2)
        if mostrar_exploracion:
            ax[3].plot(x, runs[0]["metricas"]["param_exploracion"], color=l.get_color(), lw=1.3)

    for a in ax[:2]:
        a.axhline(UMBRAL_EXITO, ls="--", c="k", lw=0.8)
        a.axhline(0, c="k", lw=0.5)
    ax[0].set(title=f"Entrenamiento (media móvil {VENTANA_MEDIA})", xlabel="episodio", ylabel="recompensa")
    ax[1].set(title="Política greedy (evaluación)", xlabel="episodio", ylabel="recompensa media")
    ax[2].set(title=f"Tasa de éxito greedy (≥{UMBRAL_EXITO})", xlabel="episodio", ylabel="%", ylim=(-2, 102))
    if mostrar_exploracion:
        ax[3].set(title="Parámetro de exploración (ε o τ)", xlabel="episodio", yscale="log")
    ax[0].set_ylim(bottom=max(ax[0].get_ylim()[0], -400))
    ax[1].set_ylim(bottom=max(ax[1].get_ylim()[0], -400))
    ax[0].legend(fontsize=7, loc="lower right")
    fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar(fig, nombre_archivo)
    return fig


def convergencia_valor(resultados, titulo, nombre_archivo=None):
    """
    Convergencia de la función de valor:
      (1) tamaño medio de la actualización |ΔQ| por paso (→ 0 cuando Q se estabiliza)
      (2) estimación V(s0) = max_a Q(s0, a) del estado inicial
      (3) fracción de estados de la tabla Q visitados al menos una vez
    """
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for nombre, runs in resultados.items():
        for i, (clave, a, suav) in enumerate((("delta_q", ax[0], True), ("v_inicial", ax[1], True),
                                               ("frac_estados", ax[2], False))):
            mu, sd = _apilar(runs, clave, suav)
            x = np.arange(1, len(mu) + 1)
            l, = a.plot(x, mu, label=nombre if i == 0 else None, lw=1.3)
            a.fill_between(x, mu - sd, mu + sd, color=l.get_color(), alpha=0.15)
    ax[0].set(title="|ΔQ| medio por paso (DQN: |error TD|)", xlabel="episodio", yscale="log")
    ax[1].set(title="V(s0) = max Q(s0,·)", xlabel="episodio")
    ax[2].set(title="Fracción de estados visitados", xlabel="episodio", ylim=(0, 1))
    ax[0].legend(fontsize=7)
    fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar(fig, nombre_archivo)
    return fig


def causas_terminales(resultados, titulo, nombre_archivo=None, ventana=500):
    """Cómo terminan los episodios a lo largo del entrenamiento (proporción por bloques de 'ventana')."""
    n = len(resultados)
    columnas = min(n, 3)
    filas = int(np.ceil(n / columnas))
    fig, axs = plt.subplots(filas, columnas, figsize=(5.5 * columnas, 3.3 * filas), squeeze=False)
    for a, (nombre, runs) in zip(axs.flat, resultados.items()):
        causas = np.concatenate([r["metricas"]["causa"][None] for r in runs])
        n_ep = causas.shape[1]
        bloques = np.arange(0, n_ep, ventana)
        prop = np.array([[np.mean(causas[:, b:b + ventana] == c) for b in bloques] for c in range(4)])
        a.stackplot(bloques + ventana / 2, prop * 100, labels=list(CAUSAS.values()), colors=COLORES_CAUSAS, alpha=0.85)
        a.set(title=nombre, xlabel="episodio", ylabel="% episodios", ylim=(0, 100), xlim=(0, n_ep))
    for a in list(axs.flat)[n:]:
        a.axis("off")
    axs.flat[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar(fig, nombre_archivo)
    return fig


def barras_resumen(filas, titulo, nombre_archivo=None):
    """Comparativa compacta: recompensa greedy final y episodios hasta convergencia."""
    nombres = [f["config"] for f in filas]
    fig, ax = plt.subplots(1, 2, figsize=(max(10, 1.3 * len(nombres)), 4))
    mu = [f["rec_greedy"][0] for f in filas]
    sd = [f["rec_greedy"][1] for f in filas]
    ax[0].bar(nombres, mu, yerr=sd, capsize=3, color="tab:blue")
    ax[0].axhline(UMBRAL_EXITO, ls="--", c="k", lw=0.8)
    ax[0].set(title="Recompensa de la política greedy final", ylabel="recompensa")
    conv = [f["conv_ep"][0] for f in filas]
    ax[1].bar(nombres, np.nan_to_num(conv, nan=0), color="tab:purple")
    for i, c in enumerate(conv):
        if np.isnan(c):
            ax[1].text(i, 0, "nunca", ha="center", va="bottom", fontsize=8)
    ax[1].set(title=f"Episodios hasta media móvil ≥ {UMBRAL_CONVERGENCIA}", ylabel="episodios")
    for a in ax:
        a.tick_params(axis="x", rotation=35, labelsize=8)
    fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar(fig, nombre_archivo)
    return fig


# ---------------------------------------------------------------------------------------------
# Agente final: episodio concreto, tabla Q y acciones
# ---------------------------------------------------------------------------------------------
def trayectoria_episodio(tray, titulo, nombre_archivo=None):
    """Evolución temporal de las observaciones, acciones y recompensa (inmediata y acumulada) en un episodio."""
    obs, acc, rec = tray["obs"], tray["acciones"], tray["recompensas"]
    t = np.arange(len(obs))
    fig, ax = plt.subplots(2, 3, figsize=(16, 7))
    ax[0, 0].plot(obs[:, 0], obs[:, 1], "-", lw=1)
    ax[0, 0].scatter(obs[0, 0], obs[0, 1], c="g", label="inicio", zorder=3)
    ax[0, 0].scatter(obs[-1, 0], obs[-1, 1], c="r", label="fin", zorder=3)
    ax[0, 0].axvspan(-0.2, 0.2, ymax=0.05, color="gold", alpha=0.6, label="plataforma")
    ax[0, 0].set(title="Trayectoria (x, y)", xlabel="x", ylabel="y", xlim=(-1, 1))
    ax[0, 0].legend(fontsize=7)
    ax[0, 1].plot(t, obs[:, 2], label="vx")
    ax[0, 1].plot(t, obs[:, 3], label="vy")
    ax[0, 1].set(title="Velocidades", xlabel="paso")
    ax[0, 1].legend(fontsize=7)
    ax[0, 2].plot(t, obs[:, 4], label="ángulo")
    ax[0, 2].plot(t, obs[:, 5], label="vel. angular")
    ax[0, 2].set(title="Orientación", xlabel="paso")
    ax[0, 2].legend(fontsize=7)
    ax[1, 0].step(t[1:], acc, where="post", lw=0.8)
    ax[1, 0].set(title="Acción tomada", xlabel="paso", yticks=range(4), yticklabels=NOMBRES_ACCIONES)
    ax[1, 1].plot(t[1:], rec, lw=0.8)
    ax[1, 1].set(title="Recompensa inmediata", xlabel="paso")
    ax[1, 2].plot(t[1:], np.cumsum(rec))
    ax[1, 2].plot(t, obs[:, 6] * 20, ":", label="pata izq. ×20")
    ax[1, 2].plot(t, obs[:, 7] * 25, ":", label="pata der. ×25")
    ax[1, 2].set(title="Recompensa acumulada y contacto de patas", xlabel="paso")
    ax[1, 2].legend(fontsize=7)
    fig.suptitle(f"{titulo} — {CAUSAS[int(tray['causa'])]}, recompensa total {np.sum(rec):.1f}")
    fig.tight_layout()
    if nombre_archivo:
        guardar(fig, nombre_archivo)
    return fig


def analisis_tabla_q(res, env, nombre_archivo=None):
    """
    Qué ha aprendido el agente (tabla Q), resumido sobre los estados en el aire (sin patas apoyadas):
      (1) acción greedy más frecuente según ángulo × velocidad angular → ¿corrige la inclinación?
      (2) acción greedy más frecuente según posición x × velocidad vx → ¿vuelve hacia la plataforma?
      (3) V(s) = max Q medio según altura y × velocidad vertical vy
      (4) histograma de visitas por estado (cuántos estados están bien estimados)
    """
    Q, visitas = res["Q"], res["visitas"]
    idx = np.array(np.unravel_index(np.arange(len(Q)), env.tamanos))   # (8, n_estados)
    en_aire = (idx[6] == 0) & (idx[7] == 0) & (visitas > 0)
    greedy = Q.argmax(1)
    V = Q.max(1)

    def mapa_accion(i, j):
        ni, nj = env.tamanos[i], env.tamanos[j]
        M = np.full((ni, nj), np.nan)
        for a in range(ni):
            for b in range(nj):
                sel = en_aire & (idx[i] == a) & (idx[j] == b)
                if sel.any():   # acción más elegida, ponderando por nº de visitas
                    M[a, b] = np.argmax(np.bincount(greedy[sel], weights=visitas[sel], minlength=4))
        return M

    def etiquetas(var):
        b = env.bordes[VARIABLES.index(var)]
        return [f"<{b[0]}"] + [f"{b[k]}..{b[k + 1]}" for k in range(len(b) - 1)] + [f">{b[-1]}"]

    fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
    cmap = plt.get_cmap("tab10", 4)
    for a, (vi, vj) in zip(ax[:2], (("angulo", "vang"), ("x", "vx"))):
        i, j = VARIABLES.index(vi), VARIABLES.index(vj)
        M = mapa_accion(i, j)
        im = a.imshow(M, cmap=cmap, vmin=-0.5, vmax=3.5, origin="lower")
        for (r, c), v in np.ndenumerate(M):
            if not np.isnan(v):
                a.text(c, r, NOMBRES_ACCIONES[int(v)], ha="center", va="center", fontsize=7)
        a.set(title=f"Acción greedy ({vi} × {vj}), en el aire", xlabel=vj, ylabel=vi,
              xticks=range(len(etiquetas(vj))), xticklabels=etiquetas(vj),
              yticks=range(len(etiquetas(vi))), yticklabels=etiquetas(vi))
    i, j = VARIABLES.index("y"), VARIABLES.index("vy")
    Vm = np.full((env.tamanos[i], env.tamanos[j]), np.nan)
    for a_ in range(env.tamanos[i]):
        for b_ in range(env.tamanos[j]):
            sel = en_aire & (idx[i] == a_) & (idx[j] == b_)
            if sel.any():
                Vm[a_, b_] = np.average(V[sel], weights=visitas[sel])
    im = ax[2].imshow(Vm, cmap="viridis", origin="lower")
    for (r, c), v in np.ndenumerate(Vm):
        if not np.isnan(v):
            ax[2].text(c, r, f"{v:.0f}", ha="center", va="center", color="w", fontsize=8)
    ax[2].set(title="V(s) = max Q medio (y × vy)", xlabel="vy", ylabel="y",
              xticks=range(len(etiquetas("vy"))), xticklabels=etiquetas("vy"),
              yticks=range(len(etiquetas("y"))), yticklabels=etiquetas("y"))
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    v = visitas[visitas > 0]
    ax[3].hist(np.log10(v), bins=40)
    ax[3].set(title=f"Visitas por estado ({len(v)}/{len(visitas)} estados visitados)",
              xlabel="log10(nº visitas)", ylabel="nº estados")
    for a in ax[:3]:
        a.tick_params(axis="x", rotation=30, labelsize=7)
        a.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    if nombre_archivo:
        guardar(fig, nombre_archivo)
    return fig


def evolucion_acciones(res, nombre_archivo=None, ventana=200):
    """Frecuencia de cada acción a lo largo del entrenamiento."""
    A = res["metricas"]["acciones"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sm = np.array([media_movil(A[:, k], ventana) for k in range(A.shape[1])])
    ax.stackplot(np.arange(1, len(A) + 1), sm * 100, labels=NOMBRES_ACCIONES, alpha=0.85)
    ax.set(title="Frecuencia de acciones durante el entrenamiento", xlabel="episodio", ylabel="%", ylim=(0, 100))
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    if nombre_archivo:
        guardar(fig, nombre_archivo)
    return fig


# ---------------------------------------------------------------------------------------------
# FrozenLake: política aprendida sobre el mapa
# ---------------------------------------------------------------------------------------------
FLECHAS = {0: "←", 1: "↓", 2: "→", 3: "↑"}


def tabla_q_de(res, n_estados):
    """Tabla Q de un resultado: la propia tabla (tabulares) o la red evaluada en cada estado one-hot (DQN)."""
    if res["Q"] is not None:
        return res["Q"]
    return np.array([res["red"].q(np.eye(n_estados)[s]) for s in range(n_estados)])


def politica_en_texto(Q, desc):
    """Mapa de FrozenLake con la acción greedy en cada casilla (H = agujero, G = meta)."""
    filas = []
    for f in range(desc.shape[0]):
        celdas = []
        for c in range(desc.shape[1]):
            letra = desc[f, c].decode()
            celdas.append(letra if letra in "HG" else FLECHAS[int(np.argmax(Q[f * desc.shape[1] + c]))])
        filas.append(" ".join(celdas))
    return "\n".join(filas)


def mapas_politica_frozenlake(resultados_por_alg, desc, titulo, nombre_archivo=None):
    """Un mapa por algoritmo: color = V(s) = max_a Q(s, a), flecha = acción greedy."""
    n = len(resultados_por_alg)
    lado = desc.shape[0]
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.6), squeeze=False)
    for a, (nombre, res) in zip(axs[0], resultados_por_alg.items()):
        Q = tabla_q_de(res, desc.size)
        V = Q.max(1).reshape(lado, lado)
        a.imshow(V, cmap="Blues", vmin=0, vmax=max(1e-9, V.max()))
        for f in range(lado):
            for c in range(lado):
                letra = desc[f, c].decode()
                texto = letra if letra in "HG" else FLECHAS[int(np.argmax(Q[f * lado + c]))]
                color = "red" if letra == "H" else ("green" if letra == "G" else "k")
                a.text(c, f, f"{texto}\n{V[f, c]:.2f}", ha="center", va="center", fontsize=9, color=color)
        a.set(title=nombre, xticks=[], yticks=[])
    fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar(fig, nombre_archivo)
    return fig
