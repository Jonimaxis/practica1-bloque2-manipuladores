"""
interfaz.py — Ventana común para probar parámetros con cualquier algoritmo.

    python experimentos/interfaz.py

Usa lanzar.py para entrenar y graficar.py para dibujar: lo que se ve aquí es EXACTAMENTE lo que saldrá
en la memoria. Lo que se prueba no se guarda hasta pulsar "Guardar para la memoria" (carpeta datos/).
Si un cambio os convence, apuntadlo también en valores/<algoritmo>.py para poder repetirlo.
"""

import importlib
import os
import pkgutil
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import lanzar                              # (antes que numpy: fija OMP_NUM_THREADS)
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import graficar
import valores
from valores import comun

POLITICAS = ["greedy", "epsilon_greedy", "softmax"]


def convertir(nombre, texto):
    """El texto de un campo, con el tipo que tiene ese parámetro en comun.BASE. Admite coma decimal."""
    texto = texto.strip()
    if nombre == "politica":
        if texto not in POLITICAS:
            raise ValueError(f"Política no válida: '{texto}'. Usa: {', '.join(POLITICAS)}")
        return texto
    try:
        numero = float(texto.replace(",", "."))
    except ValueError:
        raise ValueError(f"'{texto}' no es un número válido para {nombre}.")
    return int(numero) if nombre == "episodios" else numero


class Interfaz:
    def __init__(self, root):
        self.root = root
        root.title("Experimentos de la práctica")
        root.geometry("1400x760")
        self.cola = queue.Queue()
        self.datos = None
        self.modulos = {m.name: importlib.import_module(f"valores.{m.name}")
                        for m in pkgutil.iter_modules(valores.__path__) if m.name != "comun"}

        izq = ttk.Frame(root, padding=8)
        izq.pack(side="left", fill="y")
        der = ttk.Frame(root, padding=8)
        der.pack(side="left", fill="both", expand=True)

        marco = ttk.LabelFrame(izq, text="1. Qué se prueba", padding=6)
        marco.pack(fill="x", pady=4)
        self.algoritmo, self.parametro, self.valores = tk.StringVar(), tk.StringVar(), tk.StringVar()
        ttk.Label(marco, text="Algoritmo").grid(row=0, column=0, sticky="w")
        caja = ttk.Combobox(marco, textvariable=self.algoritmo, values=list(self.modulos), state="readonly")
        caja.grid(row=0, column=1, pady=2)
        caja.bind("<<ComboboxSelected>>", lambda _: self.cambiar_algoritmo())
        ttk.Label(marco, text="Parámetro").grid(row=1, column=0, sticky="w")
        self.caja_parametro = ttk.Combobox(marco, textvariable=self.parametro, state="readonly")
        self.caja_parametro.grid(row=1, column=1, pady=2)
        self.caja_parametro.bind("<<ComboboxSelected>>", lambda _: self.cambiar_parametro())
        ttk.Label(marco, text="Valores (separados por espacios)").grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Entry(marco, textvariable=self.valores, width=38).grid(row=3, column=0, columnspan=2, sticky="we")

        marco = ttk.LabelFrame(izq, text="2. Lo que se queda fijo", padding=6)
        marco.pack(fill="x", pady=4)
        self.base, self.entradas = {}, {}
        for fila, nombre in enumerate(comun.BASE):
            ttk.Label(marco, text=nombre).grid(row=fila, column=0, sticky="w")
            self.base[nombre] = tk.StringVar()
            self.entradas[nombre] = (ttk.Combobox(marco, textvariable=self.base[nombre], values=POLITICAS)
                                     if nombre == "politica" else ttk.Entry(marco, textvariable=self.base[nombre]))
            self.entradas[nombre].grid(row=fila, column=1, sticky="we", pady=1)
        e = comun.ENTORNO
        ttk.Label(marco, foreground="gray30", text=f"{e['id']} {e.get('map_name', '')} · semilla "
                  f"{', '.join(map(str, comun.SEMILLAS))} (en valores/comun.py)").grid(
            row=len(comun.BASE), column=0, columnspan=2, sticky="w", pady=(4, 0))

        marco = ttk.LabelFrame(izq, text="3. Ejecutar", padding=6)
        marco.pack(fill="x", pady=4)
        self.boton = ttk.Button(marco, text="Lanzar", command=self.lanzar)
        self.boton.pack(fill="x")
        self.barra = ttk.Progressbar(marco)
        self.barra.pack(fill="x", pady=4)
        self.boton_guardar = ttk.Button(marco, text="Guardar para la memoria", command=self.guardar, state="disabled")
        self.boton_guardar.pack(fill="x")
        self.estado = ttk.Label(marco, text="Listo.", wraplength=300)
        self.estado.pack(anchor="w", pady=(4, 0))

        self.figura = Figure(figsize=graficar.TAMANO)
        self.lienzo = FigureCanvasTkAgg(self.figura, master=der)
        self.lienzo.get_tk_widget().pack(fill="both", expand=True)
        self.texto = tk.Text(der, height=10, font=("DejaVu Sans Mono", 10), wrap="none")
        self.texto.pack(fill="x", pady=(6, 0))

        self.algoritmo.set(next(iter(self.modulos)))
        self.cambiar_algoritmo()

    def cambiar_algoritmo(self):
        parametros = list(self.modulos[self.algoritmo.get()].EXPERIMENTOS)
        self.caja_parametro.config(values=parametros)
        if self.parametro.get() not in parametros:
            self.parametro.set(parametros[0])
        self.cambiar_parametro()

    def cambiar_parametro(self):
        """Rellena los campos con lo que diga valores/<algoritmo>.py."""
        p = self.parametro.get()
        experimento = self.modulos[self.algoritmo.get()].EXPERIMENTOS[p]
        self.valores.set(" ".join(map(str, experimento["valores"])))
        for nombre, valor in {**comun.BASE, **experimento.get("base", {})}.items():
            self.base[nombre].set(str(valor))
            fijo = nombre == p or nombre in comun.FIJOS or (nombre == "politica" and p == "tau")
            self.entradas[nombre].config(state="disabled" if fijo else "normal")

    def lanzar(self):
        p, algoritmo = self.parametro.get(), self.modulos[self.algoritmo.get()].ALGORITMO
        try:
            valores = [convertir(p, v) for v in self.valores.get().split()]
            if not valores or len(valores) > len(graficar.COLORES):
                raise ValueError(f"Pon entre 1 y {len(graficar.COLORES)} valores.")
            base = {n: convertir(n, v.get()) for n, v in self.base.items()}
            lanzar.comprobar(algoritmo, p, base)
        except ValueError as error:
            messagebox.showerror("Revisa los datos", str(error))
            return
        self.boton.config(state="disabled")
        self.boton_guardar.config(state="disabled")
        self.barra.config(value=0, maximum=len(valores) * len(comun.SEMILLAS))
        self.estado.config(text="Entrenando...")

        def trabajo():
            try:
                datos = lanzar.ejecutar(algoritmo, p, valores, base, lambda h, t: self.cola.put(("progreso", h)))
                self.cola.put(("fin", datos))
            except Exception as error:                 # que un fallo no deje la ventana colgada
                self.cola.put(("error", repr(error)))

        threading.Thread(target=trabajo, daemon=True).start()
        self.root.after(200, self.revisar)

    def revisar(self):
        while not self.cola.empty():
            tipo, dato = self.cola.get()
            if tipo == "progreso":
                self.barra.config(value=dato)
                continue
            self.boton.config(state="normal")
            if tipo == "error":
                self.estado.config(text="Error.")
                messagebox.showerror("Error al entrenar", dato)
            else:
                self.mostrar(dato)
            return
        self.root.after(200, self.revisar)

    def mostrar(self, datos):
        self.datos = datos
        d = {**datos, "info": graficar.json.loads(datos["info"])}
        info = d["info"]
        graficar.dibujar_experimento(self.figura, d)
        self.lienzo.draw()
        filas = [(graficar.nombre_valor(info["parametro"], v), graficar.metricas(d, i))
                 for i, v in enumerate(info["valores"])]
        self.texto.delete("1.0", "end")
        self.texto.insert("end", f"{info['algoritmo']} - {info['parametro']}\n\n"
                                 f"{graficar.tabla_texto('', filas)}\n")
        self.boton_guardar.config(state="normal")
        self.estado.config(text="Terminado (sin guardar).")

    def guardar(self):
        info = graficar.json.loads(self.datos["info"])
        archivo = os.path.join(lanzar.CARPETA_DATOS, f"{info['algoritmo']}_{info['parametro']}.npz")
        if os.path.exists(archivo) and not messagebox.askokcancel("Sustituir", f"Ya existe {os.path.basename(archivo)}. ¿Sustituirlo?"):
            return
        lanzar.guardar(self.datos)
        self.boton_guardar.config(state="disabled")
        self.estado.config(text=f"Guardado en datos/{os.path.basename(archivo)}. Para la gráfica: python experimentos/graficar.py")


if __name__ == "__main__":
    raiz = tk.Tk()
    Interfaz(raiz)
    raiz.mainloop()
