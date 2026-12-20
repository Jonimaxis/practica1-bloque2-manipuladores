"""
algoritmos/dqn.py — Deep Q-Network (DQN) compatible con el proyecto compartido
(main.py, config.py, entornos.py, politicas.py, resultados.py y graficas.py).
Requiere: torch, numpy, gymnasium.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from politicas import POLITICAS, actualizar_epsilon, greedy


ACTIVACIONES = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "selu": nn.SELU,
    "tanh": nn.Tanh,
}


def _obtener_dim_estado(env):
    """Devuelve (dim_estado, es_discreto) para espacios Discrete o Box."""
    if hasattr(env.observation_space, "n"):
        return env.observation_space.n, True
    return int(np.prod(env.observation_space.shape)), False


def _codificar_estado(estado, dim_estado, es_discreto):
    """Convierte el estado a vector float32 (one-hot si es discreto)."""
    if es_discreto:
        vec = np.zeros(dim_estado, dtype=np.float32)
        vec[int(estado)] = 1.0
        return vec
    return np.asarray(estado, dtype=np.float32).flatten()


def _extraer_tabla_q(q_net, dim_estado, dispositivo):
    """Evalúa la red sobre todos los estados discretos (one-hot) para generar la tabla Q."""
    estados_onehot = torch.eye(dim_estado, dtype=torch.float32, device=dispositivo)
    with torch.no_grad():
        return q_net(estados_onehot).cpu().numpy()


class MemoriaRepeticion:
    """Buffer circular preasignado de transiciones (s, a, r, s', terminado) con muestreo O(1)."""

    def __init__(self, capacidad, n_entradas):
        self.S = np.zeros((capacidad, n_entradas), dtype=np.float32)
        self.S2 = np.zeros((capacidad, n_entradas), dtype=np.float32)
        self.A = np.zeros(capacidad, dtype=np.int64)
        self.R = np.zeros(capacidad, dtype=np.float32)
        self.D = np.zeros(capacidad, dtype=np.float32)
        self.cap, self.i, self.n = capacidad, 0, 0

    def __len__(self):
        return self.n

    def guardar(self, s, a, r, s2, terminado):
        self.S[self.i] = s
        self.A[self.i] = a
        self.R[self.i] = r
        self.S2[self.i] = s2
        self.D[self.i] = terminado
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def muestrear(self, k, rng):
        idx = rng.integers(0, self.n, size=k)
        return self.S[idx], self.A[idx], self.R[idx], self.S2[idx], self.D[idx]


class RedQ(nn.Module):
    def __init__(self, dim_entrada, num_acciones, capas_ocultas=(64, 64), activacion="relu"):
        super().__init__()
        act_cls = ACTIVACIONES[activacion]
        capas = []
        entrada_actual = dim_entrada
        for neuronas in capas_ocultas:
            capas.append(nn.Linear(entrada_actual, neuronas))
            capas.append(act_cls())
            entrada_actual = neuronas
        capas.append(nn.Linear(entrada_actual, num_acciones))
        self.red = nn.Sequential(*capas)

    def forward(self, x):
        return self.red(x)


def entrenar(env, params, rng):
    """
    Entrena un agente DQN siguiendo el formato de algoritmos/qlearning.py.
    Devuelve: (politica_final, historial)
    """
    semilla_torch = int(rng.integers(0, 2**31 - 1))
    torch.manual_seed(semilla_torch)

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dim_estado, es_discreto = _obtener_dim_estado(env)
    num_acciones = env.action_space.n

    # Parámetros obligatorios de config.py (PARAMS + PARAMS_DQN) y opcionales con valor por defecto
    gamma = params["gamma"]
    num_episodios = params["episodios"]
    nombre_politica = params["politica"]
    lr = params.get("lr", 1e-3)
    capas_ocultas = params.get("capas_ocultas", [64, 64])
    batch_size = params.get("batch", 64)
    capacidad_buffer = params.get("buffer", 50_000)
    freq_target = params.get("actualizar_objetivo_cada", 500)
    activacion = params.get("activacion", "relu")
    nombre_opt = params.get("optimizador", "adam")
    inicio_aprendizaje = params.get("inicio_aprendizaje", 200)
    freq_entrenamiento = params.get("entrenar_cada", 1)

    guardar_primera_solucion = params.get("guardar_q_primera_solucion", False) and es_discreto

    # 1. Inicialización de redes (principal y objetivo)
    q_net = RedQ(dim_estado, num_acciones, capas_ocultas, activacion).to(dispositivo)
    target_net = RedQ(dim_estado, num_acciones, capas_ocultas, activacion).to(dispositivo)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    if nombre_opt == "adam":
        optimizador = optim.Adam(q_net.parameters(), lr=lr)
    elif nombre_opt == "rmsprop":
        optimizador = optim.RMSprop(q_net.parameters(), lr=lr)
    else:
        raise ValueError(f"Optimizador no soportado: {nombre_opt}")

    criterio = nn.SmoothL1Loss() if params.get("huber_loss", True) else nn.MSELoss()

    # 2. Memoria de repetición y política
    memoria = MemoriaRepeticion(capacidad_buffer, dim_estado)
    elegir = POLITICAS[nombre_politica]
    epsilon = params["eps_inicial"]
    pasos_totales = 0

    historial = {"recompensa": [], "pasos": [], "epsilon": [], "delta_q": []}
    if guardar_primera_solucion:
        historial["Q_inicial"] = _extraer_tabla_q(q_net, dim_estado, dispositivo)

    # 3. Bucle principal de episodios (mismo esquema que qlearning.py)
    for episodio in range(1, num_episodios + 1):
        # ε se usa en ε-greedy y τ en softmax (igual que qlearning.py).
        parametro = params["tau"] if nombre_politica == "softmax" else epsilon

        estado, _ = env.reset(seed=int(rng.integers(1_000_000)))
        estado_vec = _codificar_estado(estado, dim_estado, es_discreto)

        recompensa_total, pasos, suma_delta, n_updates = 0.0, 0, 0.0, 0
        terminado = truncado = False

        while not (terminado or truncado):
            with torch.no_grad():
                estado_t = torch.from_numpy(estado_vec).unsqueeze(0).to(dispositivo)
                q_valores = q_net(estado_t).squeeze(0).cpu().numpy()

            accion = elegir(q_valores, rng, parametro)

            estado_sig, recompensa, terminado, truncado, _ = env.step(accion)
            sig_estado_vec = _codificar_estado(estado_sig, dim_estado, es_discreto)

            # Solo 'terminado' corta el valor futuro en Bellman
            memoria.guardar(estado_vec, accion, float(recompensa), sig_estado_vec, float(terminado))

            estado_vec = sig_estado_vec
            recompensa_total += recompensa
            pasos += 1
            pasos_totales += 1

            # Actualización de la red con mini-batch aleatorio
            if (
                pasos_totales >= inicio_aprendizaje
                and len(memoria) >= batch_size
                and pasos_totales % freq_entrenamiento == 0
            ):
                estados, acciones, recompensas, sig_estados, terminados = memoria.muestrear(batch_size, rng)

                estados_t = torch.from_numpy(estados).to(dispositivo)
                acciones_t = torch.from_numpy(acciones).to(dispositivo).unsqueeze(1)
                recompensas_t = torch.from_numpy(recompensas).to(dispositivo).unsqueeze(1)
                sig_estados_t = torch.from_numpy(sig_estados).to(dispositivo)
                terminados_t = torch.from_numpy(terminados).to(dispositivo).unsqueeze(1)

                q_pred = q_net(estados_t).gather(1, acciones_t)

                with torch.no_grad():
                    max_q_sig = target_net(sig_estados_t).max(dim=1, keepdim=True)[0]
                    q_objetivo = recompensas_t + gamma * max_q_sig * (1.0 - terminados_t)

                perdida = criterio(q_pred, q_objetivo)
                optimizador.zero_grad()
                perdida.backward()
                nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
                optimizador.step()

                suma_delta += float((q_objetivo - q_pred).detach().abs().mean().item())
                n_updates += 1

            # Sincronización periódica de la red objetivo
            if pasos_totales % freq_target == 0:
                target_net.load_state_dict(q_net.state_dict())

        historial["recompensa"].append(recompensa_total)
        historial["pasos"].append(pasos)
        historial["epsilon"].append(parametro)
        historial["delta_q"].append(suma_delta / n_updates if n_updates > 0 else 0.0)

        if (
            guardar_primera_solucion
            and "Q_primera_solucion" not in historial
            and recompensa_total >= params["umbral_exito"]
        ):
            historial["Q_primera_solucion"] = _extraer_tabla_q(q_net, dim_estado, dispositivo)
            historial["episodio_primera_solucion"] = episodio

        epsilon = actualizar_epsilon(epsilon, params)

    # Política voraz final para evaluación (sin explorar)
    q_net.eval()

    def politica(estado):
        vec = _codificar_estado(estado, dim_estado, es_discreto)
        with torch.no_grad():
            t = torch.from_numpy(vec).unsqueeze(0).to(dispositivo)
            q_vals = q_net(t).squeeze(0).cpu().numpy()
        return greedy(q_vals, rng)

    politica.red = q_net
    if es_discreto:
        Q = _extraer_tabla_q(q_net, dim_estado, dispositivo)
        politica.Q = Q
        historial["Q"] = Q

    return politica, historial
