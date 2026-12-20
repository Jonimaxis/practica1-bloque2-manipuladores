"""
interfaz_sarsa.py — Ventana para lanzar los barridos de parámetros de SARSA.    Responsable: Mario

    python interfaz_sarsa.py

Se elige el entorno, el algoritmo (tabla o aproximación lineal), el parámetro que se quiere probar y
sus valores; el resto de parámetros (la "base") se quedan fijos. Al terminar se ve la gráfica y la
tabla, y un valor se puede fijar en la base con un botón para pasar al siguiente parámetro.

Usa las funciones de experimentos_sarsa.py; los resultados se guardan en resultados/experimentos_sarsa/.
"""

import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

import config
import experimentos_sarsa as exp

POLITICAS = ["greedy", "epsilon_greedy", "softmax"]
PARAMETROS_NUMERICOS = ["episodios", "alpha", "gamma", "eps_inicial", "eps_min", "eps_decaimiento", "tau",
                        "orden_fourier", "alpha_decaimiento", "alpha_min"]
# Valor si la base del entorno no lo trae (son parámetros que solo usa sarsa_lineal)
POR_DEFECTO = {"orden_fourier": 3, "alpha_decaimiento": 1.0, "alpha_min": 0.0}
ENTEROS = ["episodios", "orden_fourier"]

# Sin letras griegas ni flechas: el Tk de conda solo tiene fuentes básicas de X11 y no las dibuja
EXPLICACION = {
    "politica": "Cómo elige la acción: greedy (siempre la mejor según Q), epsilon-greedy (con "
                "probabilidad epsilon una al azar) o softmax (cada acción con probabilidad según su Q).",
    "alpha": "alpha, tasa de aprendizaje: cuánto se corrige Q en cada paso. "
             "Alto: aprende rápido pero inestable. Bajo: estable pero lento.",
    "gamma": "gamma, factor de descuento: cuánto importa el futuro. "
             "Cerca de 1: planifica a largo plazo. Más bajo: miope.",
    "eps_min": "epsilon mínimo: exploración que siempre queda (epsilon-greedy). "
               "Alto: nunca deja de probar. Bajo: casi solo explota.",
    "eps_decaimiento": "Tras cada episodio epsilon = epsilon * eps_decaimiento. "
                       "Cerca de 1: epsilon baja despacio (explora durante más tiempo).",
    "tau": "tau, temperatura de softmax (se usa softmax). Alta: casi al azar. Baja: casi greedy. "
           "Tiene que ir en la escala de Q.",
    "orden_fourier": "Frecuencia máxima de las ondas coseno con las que sarsa_lineal aproxima Q. "
                     "Más orden: más detalle, pero más pesos que aprender (y más lento).",
    "alpha_decaimiento": "Tras cada episodio alpha = alpha * alpha_decaimiento (sin bajar de alpha_min). "
                         "1 = alpha fijo. Menor que 1: los pesos se asientan al final en vez de oscilar.",
}

ALGORITMOS = {
    "sarsa": "sarsa (tabla Q)",
    "sarsa_lineal": "sarsa_lineal (aproximación lineal)",
}


class Interfaz:
    def __init__(self, root):
        self.root = root
        root.title("Experimentos SARSA")
        root.geometry("1550x950")
        self.cola = queue.Queue()          # mensajes del hilo del barrido a la ventana
        self.ultimo = None                 # parámetro del último barrido
        self.inicio = None                 # hora de inicio del barrido en curso

        izquierda = ttk.Frame(root, padding=8)
        izquierda.pack(side="left", fill="y")
        derecha = ttk.Frame(root, padding=8)
        derecha.pack(side="left", fill="both", expand=True)

        self._panel_entorno(izquierda)
        self._panel_parametro(izquierda)
        self._panel_base(izquierda)
        self._panel_ejecucion(izquierda)
        self._panel_resultado(izquierda)
        self._panel_graficas(derecha)

        self.cambiar_entorno()

    # ------------------------------------------------------------------ paneles
    def _panel_entorno(self, padre):
        marco = ttk.LabelFrame(padre, text="1. Entorno y algoritmo", padding=6)
        marco.pack(fill="x", pady=4)
        self.entorno = tk.StringVar(value="frozenlake8x8")
        for clave, texto in [("frozenlake8x8", "FrozenLake 8x8 (el principal)"),
                             ("frozenlake", "FrozenLake 4x4 (pruebas rápidas)"),
                             ("lunarlander", "LunarLander (solo sarsa_lineal, varios minutos)")]:
            ttk.Radiobutton(marco, text=texto, variable=self.entorno, value=clave,
                            command=self.cambiar_entorno).pack(anchor="w")
        fila = ttk.Frame(marco)
        fila.pack(fill="x", pady=(4, 0))
        ttk.Label(fila, text="Algoritmo:").pack(side="left")
        self.algoritmo = tk.StringVar()
        self.combo_algoritmo = ttk.Combobox(fila, textvariable=self.algoritmo, state="readonly", width=34)
        self.combo_algoritmo.pack(side="left", padx=4)
        self.combo_algoritmo.bind("<<ComboboxSelected>>", lambda _: self.cambiar_algoritmo())

    def _panel_parametro(self, padre):
        marco = ttk.LabelFrame(padre, text="2. Parámetro a probar", padding=6)
        marco.pack(fill="x", pady=4)
        self.orden = ttk.Label(marco, foreground="gray30", wraplength=360, justify="left")
        self.orden.pack(anchor="w")
        self.parametro = tk.StringVar()
        self.combo_parametro = ttk.Combobox(marco, textvariable=self.parametro, state="readonly", width=20)
        self.combo_parametro.pack(anchor="w", pady=4)
        self.combo_parametro.bind("<<ComboboxSelected>>", lambda _: self.cambiar_parametro())
        self.explicacion = ttk.Label(marco, wraplength=360, justify="left")
        self.explicacion.pack(anchor="w")
        ttk.Label(marco, text="Valores (separados por espacios):").pack(anchor="w", pady=(6, 0))
        self.valores = tk.StringVar()
        ttk.Entry(marco, textvariable=self.valores, width=44).pack(anchor="w")

    def _panel_base(self, padre):
        marco = ttk.LabelFrame(padre, text="3. Base (lo que NO cambia)", padding=6)
        marco.pack(fill="x", pady=4)
        self.campos_base = {}
        self.entradas_base = {}
        ttk.Label(marco, text="politica").grid(row=0, column=0, sticky="w")
        self.campos_base["politica"] = tk.StringVar(value=config.POLITICA)
        self.entradas_base["politica"] = ttk.Combobox(marco, textvariable=self.campos_base["politica"],
                                                      values=POLITICAS, state="readonly", width=16)
        self.entradas_base["politica"].grid(row=0, column=1, sticky="w", pady=1)
        for i, nombre in enumerate(PARAMETROS_NUMERICOS, start=1):
            ttk.Label(marco, text=nombre).grid(row=i, column=0, sticky="w")
            self.campos_base[nombre] = tk.StringVar()
            self.entradas_base[nombre] = ttk.Entry(marco, textvariable=self.campos_base[nombre], width=18)
            self.entradas_base[nombre].grid(row=i, column=1, sticky="w", pady=1)
        ttk.Button(marco, text="Restaurar valores por defecto del entorno", command=self.restaurar_base).grid(
            row=len(PARAMETROS_NUMERICOS) + 1, column=0, columnspan=2, sticky="w", pady=(6, 0))

    def _panel_ejecucion(self, padre):
        marco = ttk.LabelFrame(padre, text="4. Ejecución", padding=6)
        marco.pack(fill="x", pady=4)
        fila = ttk.Frame(marco)
        fila.pack(fill="x")
        ttk.Label(fila, text="Semillas:").pack(side="left")
        self.semillas = tk.StringVar()
        ttk.Spinbox(fila, from_=1, to=20, textvariable=self.semillas, width=4).pack(side="left", padx=4)
        ttk.Label(fila, text="Primera:").pack(side="left", padx=(6, 0))
        self.primera_semilla = tk.StringVar()
        ttk.Entry(fila, textvariable=self.primera_semilla, width=5).pack(side="left", padx=4)
        ttk.Label(fila, text="Ep. evaluación:").pack(side="left", padx=(6, 0))
        self.n_eval = tk.StringVar(value=str(config.EPISODIOS_EVALUACION))
        ttk.Entry(fila, textvariable=self.n_eval, width=6).pack(side="left", padx=4)
        self.boton = ttk.Button(marco, text="Lanzar barrido", command=self.lanzar)
        self.boton.pack(fill="x", pady=(8, 4))
        self.barra = ttk.Progressbar(marco, mode="determinate")
        self.barra.pack(fill="x")
        self.estado = ttk.Label(marco, text="Listo.")
        self.estado.pack(anchor="w")

    def _panel_resultado(self, padre):
        marco = ttk.LabelFrame(padre, text="5. Resultado", padding=6)
        marco.pack(fill="x", pady=4)
        self.mejor = ttk.Label(marco, text="(lanza un barrido)", wraplength=360, justify="left")
        self.mejor.pack(anchor="w")
        fila = ttk.Frame(marco)
        fila.pack(fill="x", pady=4)
        ttk.Label(fila, text="Fijar en la base:").pack(side="left")
        self.valor_fijar = tk.StringVar()
        self.combo_fijar = ttk.Combobox(fila, textvariable=self.valor_fijar, state="disabled", width=14)
        self.combo_fijar.pack(side="left", padx=4)
        self.boton_fijar = ttk.Button(marco, text="Fijar y pasar al siguiente parámetro",
                                      command=self.fijar, state="disabled")
        self.boton_fijar.pack(fill="x")
        self.boton_ver = ttk.Button(marco, text="Ver jugar al agente (valor elegido, su mejor semilla)",
                                    command=self.ver_agente, state="disabled")
        self.boton_ver.pack(fill="x", pady=(4, 0))

    def _panel_graficas(self, padre):
        self.figura = Figure(figsize=(11, 4.5))
        self.lienzo = FigureCanvasTkAgg(self.figura, master=padre)
        NavigationToolbar2Tk(self.lienzo, padre).update()
        self.lienzo.get_tk_widget().pack(fill="both", expand=True)
        self.texto = tk.Text(padre, height=17, font=("DejaVu Sans Mono", 10), wrap="none")
        self.texto.pack(fill="x", pady=(6, 0))

    # ------------------------------------------------------------------ cambios en el formulario
    def cambiar_entorno(self):
        """Al cambiar de entorno: algoritmos posibles, base por defecto y parámetros que se pueden barrer."""
        algoritmos = exp.ENTORNOS[self.entorno.get()]["algoritmos"]
        self.combo_algoritmo.config(values=[ALGORITMOS[a] for a in algoritmos],
                                    state="readonly" if len(algoritmos) > 1 else "disabled")
        self.algoritmo.set(ALGORITMOS[algoritmos[0]])
        semillas, primera = exp.semillas_de(self.entorno.get())
        self.semillas.set(str(semillas))
        self.primera_semilla.set(str(primera))
        self.restaurar_base()
        self.parametro.set("")             # empezar por el primero del orden del entorno
        self.cambiar_algoritmo()

    def algoritmo_elegido(self):
        return next(a for a, texto in ALGORITMOS.items() if texto == self.algoritmo.get())

    def cambiar_algoritmo(self):
        parametros = exp.parametros_de(self.entorno.get(), self.algoritmo_elegido())
        self.combo_parametro.config(values=parametros)
        self.orden.config(text="Orden recomendado: " + " > ".join(parametros))
        if self.parametro.get() not in parametros:
            self.parametro.set(parametros[0])
        self.cambiar_parametro()

    def cambiar_parametro(self):
        """Rellena los valores de partida y bloquea en la base lo que no se debe tocar."""
        p = self.parametro.get()
        self.valores.set(" ".join(str(v) for v in exp.ENTORNOS[self.entorno.get()]["valores"][p]))
        self.explicacion.config(text=EXPLICACION[p])
        lineal_continuo = self.algoritmo_elegido() == "sarsa_lineal" and self.entorno.get() == "lunarlander"
        for nombre, entrada in self.entradas_base.items():
            bloqueado = (nombre == p or (nombre == "politica" and p == "tau")
                         or (nombre == "orden_fourier" and not lineal_continuo)    # en FrozenLake es one-hot
                         or (nombre in ("alpha_decaimiento", "alpha_min")
                             and self.algoritmo_elegido() != "sarsa_lineal"))
            if nombre == "politica":
                entrada.config(state="disabled" if bloqueado else "readonly")
            else:
                entrada.config(state="disabled" if bloqueado else "normal")

    def restaurar_base(self):
        base = exp.base_de(self.entorno.get())
        self.campos_base["politica"].set(base["politica"])
        for nombre in PARAMETROS_NUMERICOS:
            self.campos_base[nombre].set(str(base.get(nombre, POR_DEFECTO.get(nombre, ""))))

    def leer_formulario(self):
        """Lee y valida todos los campos. Lanza ValueError con un mensaje claro si algo está mal."""
        parametro = self.parametro.get()
        valores = [exp.convertir(v) for v in self.valores.get().split()]
        if not valores:
            raise ValueError("Escribe al menos un valor.")
        if parametro == "politica":
            malos = [v for v in valores if v not in POLITICAS]
            if malos:
                raise ValueError(f"Políticas no válidas: {malos}. Usa: {', '.join(POLITICAS)}")
        elif any(isinstance(v, str) for v in valores):
            raise ValueError(f"Los valores de {parametro} tienen que ser números (con punto: 0.1).")
        base = exp.base_de(self.entorno.get(), self.campos_base["politica"].get())
        for nombre in PARAMETROS_NUMERICOS:
            try:
                numero = float(self.campos_base[nombre].get())
            except ValueError:
                raise ValueError(f"El valor de '{nombre}' en la base no es un número.")
            base[nombre] = int(numero) if nombre in ENTEROS else numero
        try:
            semillas, n_eval = int(self.semillas.get()), int(self.n_eval.get())
            primera = int(self.primera_semilla.get())
        except ValueError:
            raise ValueError("Semillas y episodios de evaluación tienen que ser enteros.")
        if semillas < 1 or n_eval < 1 or primera < 0:
            raise ValueError("Hace falta al menos 1 semilla y 1 episodio de evaluación (y primera semilla >= 0).")
        return parametro, valores, base, semillas, primera, n_eval

    # ------------------------------------------------------------------ barrido
    def lanzar(self):
        try:
            parametro, valores, base, semillas, primera, n_eval = self.leer_formulario()
        except ValueError as e:
            messagebox.showerror("Revisa los datos", str(e))
            return
        entorno, algoritmo = self.entorno.get(), self.algoritmo_elegido()
        avisos = exp.avisos(base, parametro, valores, algoritmo, entorno)
        if any(a.startswith("ERROR") for a in avisos):
            messagebox.showerror("Combinación no válida", "\n".join(avisos))
            return
        total = len(valores) * semillas
        if entorno == "lunarlander" and not messagebox.askokcancel(
                "LunarLander tarda",
                f"Son {total} entrenamientos de {base['episodios']} episodios. Cada uno tarda unos "
                f"2-5 minutos y se hacen en paralelo, así que el barrido puede llevar de 5 a 15 minutos "
                f"(la ventana seguirá respondiendo). ¿Lanzar?"):
            return

        self.texto.delete("1.0", "end")
        for aviso in avisos:
            self.texto.insert("end", aviso + "\n")
        self.texto.insert("end", f"Entrenando {algoritmo} en {exp.ENTORNOS[entorno]['nombre']}: "
                                 f"{len(valores)} valores x {semillas} semilla(s) "
                                 f"({base['episodios']} episodios cada una)...\n")
        self.boton.config(state="disabled")
        self.boton_fijar.config(state="disabled")
        self.combo_fijar.config(state="disabled")
        self.boton_ver.config(state="disabled")
        self.barra.config(value=0, maximum=total)
        self.estado.config(text="Entrenando...")
        self.inicio = time.time()

        def trabajo():
            try:
                por_valor = exp.barrido(parametro, valores, base, semillas, algoritmo, entorno, n_eval,
                                        primera_semilla=primera,
                                        progreso=lambda h, t: self.cola.put(("progreso", h, t)))
                self.cola.put(("fin", parametro, por_valor, base, semillas, primera, algoritmo, entorno,
                               avisos))
            except Exception as e:     # que un error no deje la ventana colgada
                self.cola.put(("error", repr(e)))

        threading.Thread(target=trabajo, daemon=True).start()
        self.root.after(200, self.revisar_cola)

    def revisar_cola(self):
        """Lee los mensajes del hilo del barrido (la ventana solo se toca desde el hilo principal)."""
        try:
            while True:
                mensaje = self.cola.get_nowait()
                if mensaje[0] == "progreso":
                    _, hechas, total = mensaje
                    self.barra.config(value=hechas)
                elif mensaje[0] == "error":
                    self.boton.config(state="normal")
                    self.estado.config(text="Error.")
                    messagebox.showerror("Error en el barrido", mensaje[1])
                    return
                else:
                    self.mostrar(*mensaje[1:])
                    return
        except queue.Empty:
            pass
        minutos, segundos = divmod(int(time.time() - self.inicio), 60)
        self.estado.config(text=f"Entrenando... {int(self.barra['value'])}/{int(self.barra['maximum'])} "
                                f"terminados ({minutos}:{segundos:02d})")
        self.root.after(200, self.revisar_cola)

    def mostrar(self, parametro, por_valor, base, semillas, primera, algoritmo, entorno, avisos):
        texto = exp.tabla(parametro, por_valor, entorno)
        exp.dibujar(self.figura, parametro, por_valor, exp.titulo(parametro, algoritmo, entorno, semillas), entorno)
        self.lienzo.draw()
        ruta = exp.guardar(self.figura, parametro, entorno, algoritmo, base, semillas, texto, por_valor, primera)
        self.ultima_ruta = ruta

        mejor = exp.mejor_valor(por_valor, entorno)
        self.texto.delete("1.0", "end")
        for aviso in avisos:
            self.texto.insert("end", aviso + "\n")
        base_txt = ", ".join(f"{k}={v}" for k, v in base.items() if k != parametro)
        self.texto.insert("end", f"{algoritmo} · Base: {base_txt}\n\n{texto}\n\n{exp.leyenda(entorno)}\n"
                                 f"Guardado en {ruta}.png, .txt y .npz (agentes)\n")

        self.ultimo = parametro
        self.mejor.config(text=exp.texto_mejor(parametro, por_valor, entorno))
        self.combo_fijar.config(values=[str(v) for v in por_valor], state="readonly")
        self.valor_fijar.set(str(mejor))
        self.boton_fijar.config(state="normal")
        self.boton_ver.config(state="normal")
        self.boton.config(state="normal")
        minutos, segundos = divmod(int(time.time() - self.inicio), 60)
        self.estado.config(text=f"Terminado en {minutos}:{segundos:02d}.")

    def ver_agente(self):
        """Abre ver_agente_sarsa.py en otro proceso (su ventana no bloquea esta)."""
        carpeta = os.path.dirname(os.path.abspath(__file__))
        subprocess.Popen([sys.executable, os.path.join(carpeta, "ver_agente_sarsa.py"), self.ultima_ruta + ".npz",
                          "--valor", self.valor_fijar.get()], cwd=carpeta)
        self.estado.config(text=f"Abriendo el agente con {self.ultimo}={self.valor_fijar.get()} "
                                f"(los resultados salen en la terminal)...")

    def fijar(self):
        """Pone el valor elegido en la base y pasa al siguiente parámetro del orden recomendado."""
        parametro, valor = self.ultimo, self.valor_fijar.get()
        if parametro == "tau":
            self.campos_base["politica"].set("softmax")
        self.campos_base[parametro].set(valor)
        orden = exp.parametros_de(self.entorno.get(), self.algoritmo_elegido())
        self.boton_fijar.config(state="disabled")
        if parametro not in orden or parametro == orden[-1]:
            self.estado.config(text=f"{parametro}={valor} fijado en la base. Era el último parámetro.")
            return
        siguiente = orden[orden.index(parametro) + 1]
        self.parametro.set(siguiente)
        self.cambiar_parametro()
        self.estado.config(text=f"{parametro}={valor} fijado en la base. Siguiente: {siguiente}.")


if __name__ == "__main__":
    raiz = tk.Tk()
    Interfaz(raiz)
    raiz.mainloop()
