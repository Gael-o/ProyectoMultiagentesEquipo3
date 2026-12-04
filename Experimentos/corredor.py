import matplotlib
matplotlib.use("Agg")
# ---- cell 2
# @title
# ===== 0. Librerías (numpy, pandas y matplotlib: ya vienen en Colab, no se instala nada) =====
from collections import deque, Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
try:
    from IPython.display import display, HTML
except ImportError:          # fuera de Jupyter/Colab
    display, HTML = print, None

# ---- cell 4
# @title
# ===== 1. Parámetros y datos =====
SEMILLA = 42
ESCENARIO_I01 = "mañana"          # "mañana" | "mediodía" | "tarde"

# --- I01: matriz origen -> destino (veh/h) del croquis "Intersección 01" ---
MATRIZ_OD_I01 = {
    "mañana":   {"GR": {"GR": 0, "GS": 196, "DE": 57, "TM": 52},  "GS": {"GR": 328, "GS": 0, "DE": 55, "TM": 71},
                 "DE": {"GR": 179, "GS": 291, "DE": 0, "TM": 78}, "TM": {"GR": 245, "GS": 131, "DE": 55, "TM": 33}},
    "mediodía": {"GR": {"GR": 0, "GS": 315, "DE": 145, "TM": 111}, "GS": {"GR": 312, "GS": 0, "DE": 63, "TM": 137},
                 "DE": {"GR": 221, "GS": 318, "DE": 0, "TM": 80},  "TM": {"GR": 285, "GS": 105, "DE": 55, "TM": 140}},
    "tarde":    {"GR": {"GR": 0, "GS": 241, "DE": 96, "TM": 156},  "GS": {"GR": 274, "GS": 0, "DE": 79, "TM": 163},
                 "DE": {"GR": 237, "GS": 408, "DE": 0, "TM": 77},  "TM": {"GR": 327, "GS": 81, "DE": 92, "TM": 141}},
}

# --- I02: solo movimientos de frente (como en el notebook original) ---
OD_I02 = {"SO": {"NE": 1.0}, "NE": {"SO": 1.0}, "NO": {"SE": 1.0}, "SE": {"NO": 1.0}}

# --- I06: probabilidades de destino por acceso (notebook original de la rotonda) ---
OD_I06 = {
    "SE": {"NO": 0.50, "SO": 0.30, "NE": 0.14, "SE": 0.06},
    "NO": {"SE": 0.48, "NE": 0.33, "SO": 0.13, "NO": 0.06},
    "SO": {"NO": 0.50, "NE": 0.24, "SE": 0.20, "SO": 0.06},
    "NE": {"SO": 0.62, "SE": 0.20, "NO": 0.12, "NE": 0.06},
}

# --- Demanda base (veh/h) en las entradas EXTERNAS del corredor ---
od01 = MATRIZ_OD_I01[ESCENARIO_I01]
DEMANDA_BASE_VPH = {
    ("I01", "GS"): sum(od01["GS"].values()),   # Garza Sada
    ("I01", "DE"): sum(od01["DE"].values()),   # Del Estado
    ("I01", "TM"): sum(od01["TM"].values()),   # Tec de Monterrey
    ("I02", "NO"): 384,                        # Junco de la Vega (desde el NO)
    ("I02", "SE"): 170,                        # Junco de la Vega (desde el SE)
    ("I06", "NO"): 764,
    ("I06", "SE"): 938,
    ("I06", "NE"): 357,
}

MAX_SALTOS = 3          # máximo de intersecciones que encadena la ruta de un vehículo
LARGO_CARRIL = 10       # celdas de cada carril de entrada y de salida (espacio para que se forme la fila)

for k, v in DEMANDA_BASE_VPH.items():
    print(f"{k[0]}-{k[1]:<3} {v:>4} veh/h  ->  p(llegada por paso) = {v/3600:.3f}")
print("Total externo:", sum(DEMANDA_BASE_VPH.values()), "veh/h")

# ---- cell 6
# @title
# ===== 2. Entorno: celdas, intersecciones y red (geometría del diseño en Unity) =====
ENTRADA, SALIDA, CAJON, ENLACE = "entrada", "salida", "cajon", "enlace"

# --- Diseño del corredor tomado del dibujo en Unity (coordenadas del dibujo, en píxeles; y hacia abajo) ---
# Para cada intersección: su centro y, por acceso, un punto sobre la calle (solo define la DIRECCIÓN del acceso).
DISENO_UNITY = {
    "I01": {"centro": (362, 457), "accesos": {"GR": (505, 405), "GS": (312, 354), "DE": (317, 475), "TM": (415, 580)}},
    "I02": {"centro": (673, 420), "accesos": {"SO": (580, 437), "NO": (613, 333), "SE": (750, 523), "NE": (765, 279)}},
    "I06": {"centro": (765, 279), "accesos": {"SO": (673, 420), "NO": (700, 120), "NE": (823, 190), "SE": (817, 417)}},
}
# Trazo de cada tramo del corredor entre dos intersecciones (incluye las curvas del dibujo)
TRAZO_ENLACE = {
    ("I01", "I02"): [(362, 457), (505, 405), (580, 437), (673, 420)],
    ("I02", "I06"): [(673, 420), (765, 279)],
}
# Escala: el tramo más corto (I02–I06) debe alojar un carril de salida y uno de entrada de LARGO_CARRIL
# celdas más 4 celdas de enlace (26 celdas de centro a centro). Todo lo demás se escala igual.
_d = DISENO_UNITY
ESCALA = 26 / np.hypot(_d["I06"]["centro"][0] - _d["I02"]["centro"][0], _d["I06"]["centro"][1] - _d["I02"]["centro"][1])

def a_mundo(p):
    """Píxel del dibujo -> coordenadas de la simulación (celdas; y hacia arriba)."""
    return np.array([p[0] * ESCALA, -p[1] * ESCALA])

def derecha(h):
    """Vector a la derecha de una dirección de avance (circulación por la derecha)."""
    return np.array([h[1], -h[0]])


class Celda:
    """Un espacio de la vialidad donde cabe exactamente un vehículo."""
    def __init__(self, cid, x, y, tipo, inter=None, acceso=None):
        self.id, self.x, self.y, self.tipo = cid, float(x), float(y), tipo
        self.inter, self.acceso = inter, acceso
        self.linea_alto = False     # True en la última celda de un carril de entrada
        self.semaforo = None        # controlador que regula esta línea de alto (se asigna después)
        self.grupo = None           # grupo de movimientos al que pertenece este acceso (p. ej. "NS")


class Cruce:
    """Cruce de 4 accesos con un cajón central de 4 celdas (2×2) y circulación por la derecha.

    - Cada acceso tiene un carril de entrada y uno de salida de LARGO_CARRIL celdas, orientados en la dirección
      del dibujo (no tienen que formar ángulos rectos).
    - Los accesos se ordenan en sentido antihorario; el acceso k entra al cajón por la celda k y los vehículos
      recorren el cajón en sentido antihorario: 1 celda = vuelta a la derecha, 2 = de frente,
      3 = vuelta a la izquierda, 4 = vuelta en U.
    """
    def __init__(self, nombre, red, diseno, grupos, od):
        self.nombre, self.red = nombre, red
        self.entrada, self.salida = {}, {}     # acceso -> lista de ids (de afuera hacia el cruce / hacia afuera)
        self.grupo_de_acceso = dict(grupos)    # acceso -> grupo semafórico
        self.od = {a: dict(f) for a, f in od.items()}
        self.centro = a_mundo(diseno["centro"])
        self.u = {}                            # acceso -> dirección unitaria hacia afuera
        for a, p in diseno["accesos"].items():
            v = a_mundo(p) - self.centro
            self.u[a] = v / np.linalg.norm(v)
        orden = sorted(self.u, key=lambda a: np.arctan2(self.u[a][1], self.u[a][0]))   # antihorario
        self.lado = {a: k for k, a in enumerate(orden)}
        self.cajon = [self._celda(f"cajon:{k}", *(self.centro + 0.5 * self.u[a] + 0.5 * derecha(-self.u[a])), CAJON)
                      for k, a in enumerate(orden)]
        for a in orden:
            u, L = self.u[a], LARGO_CARRIL
            pin = [self.centro + u * (0.5 + j) + 0.5 * derecha(-u) for j in range(L, 0, -1)]   # de afuera hacia el cruce
            pout = [self.centro + u * (0.5 + j) + 0.5 * derecha(u) for j in range(1, L + 1)]  # del cruce hacia afuera
            self.entrada[a] = [self._celda(f"in:{a}:{k}", *p, ENTRADA, a) for k, p in enumerate(pin)]
            self.salida[a] = [self._celda(f"out:{a}:{k}", *p, SALIDA, a) for k, p in enumerate(pout)]
            alto = self.red.celdas[self.entrada[a][-1]]
            alto.linea_alto, alto.grupo = True, self.grupo_de_acceso[a]

    def _celda(self, cid, x, y, tipo, acceso=None):
        c = Celda(f"{self.nombre}:{cid}", x, y, tipo, self.nombre, acceso)
        self.red.celdas[c.id] = c
        return c.id

    def ruta_interna(self, a_in, a_out):
        k, d = self.lado[a_in], self.lado[a_out]
        n = (d - k) % 4 or 4
        return [self.cajon[(k + i) % 4] for i in range(n)]


# Grupos semafóricos: accesos opuestos comparten el verde
GRUPOS = {
    "I01": {"GS": "NS", "TM": "NS", "GR": "EO", "DE": "EO"},
    "I02": {"SO": "EO", "NE": "EO", "NO": "NS", "SE": "NS"},
    "I06": {"NO": "NO-SE", "SE": "NO-SE", "SO": "SO-NE", "NE": "SO-NE"},
}
OD_POR_INTERSECCION = {"I01": MATRIZ_OD_I01[ESCENARIO_I01], "I02": OD_I02, "I06": OD_I06}

# (intersección, acceso de salida) -> (intersección siguiente, acceso de entrada)
ENLACES = {
    ("I01", "GR"): ("I02", "SO"),
    ("I02", "SO"): ("I01", "GR"),
    ("I02", "NE"): ("I06", "SO"),
    ("I06", "SO"): ("I02", "NE"),
}

class RedCorredor:
    """Las tres intersecciones del diseño en Unity unidas por los tramos del corredor."""
    def __init__(self):
        self.celdas = {}
        self.reservas = {}   # celda del cajón -> id del vehículo que la reservó al entrar (regla R2)
        self.inter = {i: Cruce(i, self, DISENO_UNITY[i], GRUPOS[i], OD_POR_INTERSECCION[i]) for i in DISENO_UNITY}
        self.enlace = {}     # (inter, acceso de salida) -> ids de las celdas de enlace
        for (ia, sa), (ib, eb) in ENLACES.items():
            p = self.celdas[self.inter[ia].salida[sa][-1]]
            q = self.celdas[self.inter[ib].entrada[eb][0]]
            trazo = TRAZO_ENLACE.get((ia, ib)) or TRAZO_ENLACE[(ib, ia)][::-1]
            # puntos intermedios del trazo (curvas), desplazados al carril de la derecha según el sentido
            puntos = [np.array([p.x, p.y])]
            for k in range(1, len(trazo) - 1):
                w = a_mundo(trazo[k]); h = w - a_mundo(trazo[k - 1])
                puntos.append(w + 0.5 * derecha(h / np.linalg.norm(h)))
            puntos.append(np.array([q.x, q.y]))
            tramos = [np.linalg.norm(b - a) for a, b in zip(puntos, puntos[1:])]
            largo = sum(tramos)
            n = max(0, int(round(largo)) - 1)
            ids = []
            for k in range(1, n + 1):
                s = k / (n + 1) * largo                  # distancia recorrida sobre el trazo
                for (a, b), t in zip(zip(puntos, puntos[1:]), tramos):
                    if s <= t:
                        x, y = a + (b - a) * (s / t)
                        break
                    s -= t
                c = Celda(f"enlace:{ia}{sa}-{ib}{eb}:{k}", x, y, ENLACE)
                self.celdas[c.id] = c
                ids.append(c.id)
            self.enlace[(ia, sa)] = ids
        # Entradas y salidas externas = accesos que no están conectados con otra intersección
        destinos_internos = set(ENLACES.values())
        self.entradas_externas = [(i, a) for i, I in self.inter.items() for a in I.entrada if (i, a) not in destinos_internos]
        self.salidas_externas = [(i, a) for i, I in self.inter.items() for a in I.salida if (i, a) not in ENLACES]
        self.lineas_alto = [cid for cid, c in self.celdas.items() if c.linea_alto]

    def construir_ruta(self, inter, acceso, rng):
        """Encadena intersecciones: en cada una elige la salida con su matriz OD y, si esa salida
        lleva a otra intersección, sigue por el enlace. Devuelve (lista de celdas, destino final)."""
        ruta, saltos = [], 0
        while True:
            I = self.inter[inter]
            ruta += I.entrada[acceso]
            opciones = {d: w for d, w in I.od[acceso].items() if w > 0}
            if saltos >= MAX_SALTOS:   # evita rutas infinitas: después de cierto número de cruces, solo salidas externas
                opciones = {d: w for d, w in opciones.items() if (inter, d) not in ENLACES} or opciones
            destinos = list(opciones)
            pesos = np.array([opciones[d] for d in destinos], dtype=float)
            salida = destinos[rng.choice(len(destinos), p=pesos / pesos.sum())]
            ruta += I.ruta_interna(acceso, salida) + I.salida[salida]
            if (inter, salida) in ENLACES:
                ruta += self.enlace[(inter, salida)]
                inter, acceso = ENLACES[(inter, salida)]
                saltos += 1
            else:
                return ruta, (inter, salida)


RED = RedCorredor()
print(f"Escala: {1 / ESCALA:.1f} píxeles del dibujo por celda")
print(f"Celdas en la red: {len(RED.celdas)}")
for (ia, sa), ids in RED.enlace.items():
    print(f"  Enlace {ia}-{sa} -> {ENLACES[(ia, sa)][0]}: {len(ids)} celdas")
print("Entradas externas:", RED.entradas_externas)
print("Salidas externas: ", RED.salidas_externas)
print("Líneas de alto (donde habrá semáforo):", len(RED.lineas_alto))

# ---- cell 7
# @title
# ===== Vista rápida del entorno unido (la visualización completa se arma en la sección 9) =====
COLOR_TIPO = {ENTRADA: "#9DB4D3", SALIDA: "#E8B796", CAJON: "#3E4651", ENLACE: "#B8C2A0"}

def posicion_etiqueta(I):
    """Etiqueta de cada intersección, debajo de su centro."""
    return I.centro[0], I.centro[1] - LARGO_CARRIL - 3

def dibujar_red(ax, red=RED, tenue=False):
    """tenue=True: fondo atenuado para que destaquen los vehículos (se usa en la animación)."""
    for tipo, color in COLOR_TIPO.items():
        pts = [(c.x, c.y) for c in red.celdas.values() if c.tipo == tipo]
        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, s=22 if tenue else 26, marker="s", c=color, alpha=0.5 if tenue else 1, lw=0, zorder=1)
    for nombre, I in red.inter.items():
        x, y = posicion_etiqueta(I)
        ax.text(x, y, nombre, ha="center", fontsize=10, fontweight="bold", color="#263238")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    if tenue:
        return
    alto = [red.celdas[c] for c in red.lineas_alto]
    ax.scatter([c.x for c in alto], [c.y for c in alto], s=26, marker="s", facecolors="none",
               edgecolors="#C62828", linewidths=1.4, zorder=2)
    for nombre, I in red.inter.items():      # nombre de cada acceso al final de su carril de entrada
        for a, ids in I.entrada.items():
            c = red.celdas[ids[0]]
            p = np.array([c.x, c.y]) + 1.6 * I.u[a]
            ax.text(p[0], p[1], a, ha="center", va="center", fontsize=7.5, color="#52514e")

fig, ax = plt.subplots(figsize=(14, 8))
dibujar_red(ax)
ax.legend(handles=[Patch(fc=c, label=t) for t, c in COLOR_TIPO.items()] +
          [Patch(fc="none", ec="#C62828", label="línea de alto (semáforo)")],
          loc="upper center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01))
ax.set_title("Corredor según el diseño en Unity: I01 (izquierda) — I02 (centro) — I06 (derecha)", fontweight="bold")
plt.tight_layout(); plt.close("all")

# ---- cell 9
# @title
# ===== 3. Agente vehículo =====
class AgenteVehiculo:
    AVANZANDO, DETENIDO, ESPERANDO, TERMINADO = "avanzando", "detenido", "esperando", "terminado"

    def __init__(self, vid, origen, destino, ruta, red, t_llegada, t_creacion):
        self.id = vid
        self.origen, self.destino = origen, destino
        self.ruta, self.idx, self.red = list(ruta), 0, red
        self.velocidad = 1                     # celdas por paso
        self.estado = self.AVANZANDO
        self.t_llegada, self.t_creacion, self.t_salida = t_llegada, t_creacion, None
        self.pasos_detenido = self.pasos_esperando = self.espera_actual = 0
        self.direccion = self._calcular_direccion()

    # ---------- percepción ----------
    @property
    def celda(self):
        return self.ruta[self.idx]

    @property
    def pos(self):
        c = self.red.celdas[self.celda]
        return (c.x, c.y)

    @property
    def celdas_restantes(self):
        return len(self.ruta) - 1 - self.idx

    def siguiente(self):
        return self.ruta[self.idx + 1] if self.idx + 1 < len(self.ruta) else None

    def _calcular_direccion(self):
        sig = self.siguiente()
        if sig is None:
            return getattr(self, "direccion", (0.0, 0.0))
        a, b = self.red.celdas[self.celda], self.red.celdas[sig]
        d = np.hypot(b.x - a.x, b.y - a.y)
        return ((b.x - a.x) / d, (b.y - a.y) / d) if d > 0 else (0.0, 0.0)

    # ---------- decisión y acción ----------
    def step(self, ocupadas, t):
        """Un paso de simulación. `ocupadas` es el conjunto de celdas con vehículo (se actualiza al moverse)."""
        if self.estado == self.TERMINADO:
            return
        sig = self.siguiente()

        # R0. Fin de la ruta: abandona el corredor
        if sig is None:
            ocupadas.discard(self.celda)
            self.estado, self.t_salida = self.TERMINADO, t
            return

        actual, prox = self.red.celdas[self.celda], self.red.celdas[sig]

        # R1. Semáforo: en la línea de alto solo cruza si su grupo tiene verde
        if actual.linea_alto and actual.semaforo is not None and not actual.semaforo.permite_paso(actual.grupo):
            return self._quedarse(self.DETENIDO)

        # R2. No bloquear el cajón del cruce: solo entra si puede atravesarlo completo. Sus celdas del cajón y la
        #     primera celda de salida deben estar libres, y ninguna celda del cajón puede estar reservada por otro
        #     vehículo. Al entrar, reserva las celdas del cajón que va a recorrer.
        if prox.tipo == CAJON and actual.tipo != CAJON:
            k = self.idx + 1
            while self.red.celdas[self.ruta[k]].tipo == CAJON:
                k += 1
            cajon = self.ruta[self.idx + 1:k]
            if any(c in ocupadas for c in self.ruta[self.idx + 1:k + 1]) or any(c in self.red.reservas for c in cajon):
                return self._quedarse(self.ESPERANDO)
            for c in cajon:
                self.red.reservas[c] = self.id

        # R3. No colisión: solo avanza si la celda de enfrente está libre
        if sig in ocupadas:
            return self._quedarse(self.ESPERANDO)

        if self.red.reservas.get(self.celda) == self.id:      # libera la celda del cajón que deja atrás
            del self.red.reservas[self.celda]
        ocupadas.discard(self.celda)
        self.idx += 1
        ocupadas.add(self.celda)
        self.estado, self.espera_actual = self.AVANZANDO, 0
        self.direccion = self._calcular_direccion()

    def _quedarse(self, estado):
        self.estado = estado
        self.espera_actual += 1
        if estado == self.DETENIDO:
            self.pasos_detenido += 1
        else:
            self.pasos_esperando += 1

    # ---------- métricas individuales ----------
    def tiempo_espera_total(self):
        """Pasos perdidos: fila fuera del corredor + detenido en rojo + esperando por otros."""
        return (self.t_creacion - self.t_llegada) + self.pasos_detenido + self.pasos_esperando

# ---- cell 12
# @title
# ===== 4. Agente controlador semafórico =====
VERDE, AMARILLO, TODO_ROJO, ROJO = "verde", "amarillo", "todo_rojo", "rojo"

# Parámetros modificables de la política de tiempos fijos (1 paso = 1 s)
TIEMPOS_VERDE = {
    "I01": {"EO": 25, "NS": 25},
    "I02": {"EO": 30, "NS": 30},
    "I06": {"SO-NE": 25, "NO-SE": 25},
}
AMARILLO_S = 3
TODO_ROJO_S = 2


class ControladorSemaforico:
    """Agente controlador de una intersección. La política base es de TIEMPOS FIJOS."""

    def __init__(self, inter, grupos, verde, amarillo=AMARILLO_S, todo_rojo=TODO_ROJO_S):
        self.inter = inter
        self.grupos = list(grupos)
        self.verde = dict(verde)
        self.amarillo, self.todo_rojo = amarillo, todo_rojo
        self.secuencia = []
        for g in self.grupos:
            self.secuencia += [(VERDE, g), (AMARILLO, g), (TODO_ROJO, None)]
        self.i_fase, self.t_fase = 0, 0          # estado actual y tiempo transcurrido en la fase
        self.detectores = {g: [] for g in self.grupos}   # los asigna la simulación
        self.cambios = []                        # (paso, fase, grupo) cada vez que cambia la fase
        self.duracion_verdes = []                # (grupo, duración) de cada verde terminado

    # ---------- estado ----------
    @property
    def fase(self):
        return self.secuencia[self.i_fase][0]

    @property
    def grupo_fase(self):
        return self.secuencia[self.i_fase][1]

    def permite_paso(self, grupo):
        return self.fase == VERDE and self.grupo_fase == grupo

    def luz(self, grupo):
        """Color que ve el grupo: verde, amarillo o rojo (el todo rojo se ve como rojo)."""
        return self.fase if (self.grupo_fase == grupo and self.fase in (VERDE, AMARILLO)) else ROJO

    # ---------- política ----------
    def terminar_verde(self, sim):
        """Política FIJA: termina el verde al cumplirse su duración. La heurística sobrescribe este método."""
        return self.t_fase >= self.verde[self.grupo_fase]

    def _fin_de_fase(self, sim):
        if self.fase == VERDE:
            return self.terminar_verde(sim)
        return self.t_fase >= (self.amarillo if self.fase == AMARILLO else self.todo_rojo)

    # ---------- dinámica ----------
    def step(self, sim):
        self.t_fase += 1
        if self._fin_de_fase(sim):
            if self.fase == VERDE:
                self.duracion_verdes.append((self.grupo_fase, self.t_fase))
            self.i_fase = (self.i_fase + 1) % len(self.secuencia)
            self.t_fase = 0
            self.cambios.append((sim.t, self.fase, self.grupo_fase))
        self.verificar_seguridad()

    def verificar_seguridad(self):
        verdes = [g for g in self.grupos if self.permite_paso(g)]
        assert len(verdes) <= 1, f"{self.inter}: movimientos incompatibles en verde {verdes}"


def crear_controladores_fijos(red, tiempos=None, clase=ControladorSemaforico, **kwargs):
    """Crea un controlador por intersección y lo conecta con sus líneas de alto."""
    tiempos = tiempos or TIEMPOS_VERDE
    ctrls = []
    for nombre, I in red.inter.items():
        grupos = list(tiempos[nombre].keys())
        ctrl = clase(nombre, grupos, tiempos[nombre], **kwargs)
        for cids in I.entrada.values():
            red.celdas[cids[-1]].semaforo = ctrl
        ctrls.append(ctrl)
    return ctrls

# ---- cell 14
# @title
# ===== 5. Detectores =====
LARGO_ZONA = 3     # celdas antes de la línea de alto
VENTANA = 60       # pasos de la ventana móvil (Δt)


class Detector:
    def __init__(self, red, inter, acceso, largo=LARGO_ZONA, ventana=VENTANA):
        self.id = f"D-{inter}-{acceso}"
        self.inter, self.acceso = inter, acceso
        self.carril = red.inter[inter].entrada[acceso]
        self.zona = self.carril[-largo:]
        self.grupo = red.celdas[self.carril[-1]].grupo
        self.ventana = ventana
        self._llegadas = deque(maxlen=ventana)   # N por paso dentro de la ventana
        self._ocupado = deque(maxlen=ventana)    # 1 si la zona estuvo ocupada en ese paso
        self._ids_previos = set()
        self.N_total = self.T_ocupado_total = self.T_total = 0
        self.fila = self.espera = self.espera_max = self.fila_max = 0
        self.serie_fila, self.serie_n, self.serie_ocup = [], [], []   # series por paso (para métricas con calentamiento)

    def medir(self, mapa):
        """`mapa`: celda -> vehículo que la ocupa (lo arma la simulación en cada paso)."""
        ids = {mapa[c].id for c in self.zona if c in mapa}
        n = len(ids - self._ids_previos)          # vehículos que acaban de entrar a la zona
        self._ids_previos = ids
        ocupado = 1 if ids else 0
        self._llegadas.append(n); self._ocupado.append(ocupado)
        self.N_total += n; self.T_ocupado_total += ocupado; self.T_total += 1
        # Fila: celdas ocupadas seguidas desde la línea de alto hacia atrás
        q = 0
        for c in reversed(self.carril):
            if c not in mapa:
                break
            q += 1
        self.fila, self.fila_max = q, max(self.fila_max, q)
        self.espera = sum(mapa[c].espera_actual for c in self.carril if c in mapa)
        self.espera_max = max((mapa[c].espera_actual for c in self.carril if c in mapa), default=0)   # equidad (Q-Learning)
        self.serie_fila.append(q); self.serie_n.append(n); self.serie_ocup.append(ocupado)

    # ---------- mediciones en la ventana móvil (para el controlador) ----------
    def volumen(self, por_hora=True):
        dt = len(self._llegadas)
        v = sum(self._llegadas) / dt if dt else 0.0
        return v * 3600 if por_hora else v

    def ocupacion(self):
        dt = len(self._ocupado)
        return 100 * sum(self._ocupado) / dt if dt else 0.0

    # ---------- mediciones acumuladas (para los experimentos) ----------
    def volumen_total(self, por_hora=True):
        v = self.N_total / self.T_total if self.T_total else 0.0
        return v * 3600 if por_hora else v

    def ocupacion_total(self):
        return 100 * self.T_ocupado_total / self.T_total if self.T_total else 0.0


def crear_detectores(red):
    return [Detector(red, i, a) for i, I in red.inter.items() for a in I.entrada]

# ---- cell 16
# @title
# ===== 6. Heurística: controlador actuado por prioridad =====
PESOS = {"v": 0.2, "o": 0.2, "q": 0.3, "e": 0.3}
REFS = {"V": 1800.0, "Q": LARGO_CARRIL, "E": 300.0}
G_MIN, G_MAX, DELTA = 10, 50, 0.1


def prioridad_carril(V, O, Q, E, pesos=PESOS, refs=REFS):
    """h_d = w_v·V/V_ref + w_o·O/100 + w_q·Q/Q_ref + w_e·E/E_ref"""
    return (pesos["v"] * V / refs["V"] + pesos["o"] * O / 100
            + pesos["q"] * Q / refs["Q"] + pesos["e"] * E / refs["E"])


def prioridad_grupo(detectores, pesos=PESOS, refs=REFS):
    """H_g = suma de h_d de los carriles del grupo, con las mediciones de la ventana móvil."""
    return sum(prioridad_carril(d.volumen(), d.ocupacion(), d.fila, d.espera, pesos, refs) for d in detectores)


def decidir_cambio(t_verde, H_verde, H_rojo, g_min=G_MIN, g_max=G_MAX, delta=DELTA):
    """Reglas H1–H4. Devuelve (cambiar: bool, motivo: str)."""
    if t_verde < g_min:
        return False, "H1 verde mínimo"
    if H_rojo <= 0:
        return False, "H2 sin demanda en rojo"
    if t_verde >= g_max:
        return True, "H3 verde máximo"
    if H_rojo > H_verde + delta:
        return True, "H4 mayor prioridad"
    return False, "mantener"


class ControladorHeuristico(ControladorSemaforico):
    """Hereda fases y seguridad del controlador fijo; solo cambia la decisión de terminar el verde."""

    def __init__(self, *args, g_min=G_MIN, g_max=G_MAX, delta=DELTA, pesos=PESOS, refs=REFS, **kwargs):
        super().__init__(*args, **kwargs)
        self.g_min, self.g_max, self.delta, self.pesos, self.refs = g_min, g_max, delta, pesos, refs
        self.decisiones = []      # (paso, motivo, H_verde, H_rojo) cada vez que termina un verde
        self.serie_H = []         # (paso, {grupo: H}) para graficar

    def H(self, grupo):
        return prioridad_grupo(self.detectores[grupo], self.pesos, self.refs)

    def terminar_verde(self, sim):
        actual = self.grupo_fase
        otro = next(g for g in self.grupos if g != actual)
        H_verde, H_rojo = self.H(actual), self.H(otro)
        self.serie_H.append((sim.t, {actual: H_verde, otro: H_rojo}))
        cambiar, motivo = decidir_cambio(self.t_fase, H_verde, H_rojo, self.g_min, self.g_max, self.delta)
        if cambiar:
            self.decisiones.append((sim.t, motivo, H_verde, H_rojo))
        return cambiar


def crear_controladores_heuristicos(red):
    return crear_controladores_fijos(red, clase=ControladorHeuristico)

# ---- cell 17
# @title
# ===== 7. Modelo: actualización paso a paso =====
class SimulacionCorredor:
    def __init__(self, factor_demanda=1.0, demanda_vph=None, semilla=SEMILLA, crear_controladores=crear_controladores_fijos,
                 registrar_historial=True):
        self.rng = np.random.default_rng(semilla)
        self.red = RedCorredor()
        demanda = demanda_vph or DEMANDA_BASE_VPH
        self.p_llegada = {k: min(1.0, v / 3600 * factor_demanda) for k, v in demanda.items()}
        self.ocupadas, self.mapa = set(), {}
        self.activos, self.terminados = [], []
        self.cola_externa = {k: deque() for k in self.red.entradas_externas}   # tiempos de llegada en espera
        self.t, self.contador_id, self.colisiones, self.creados = 0, 0, 0, 0
        # Detectores (entorno) y controladores (agentes); cada controlador recibe los detectores de sus grupos
        self.detectores = crear_detectores(self.red)
        self.controladores = crear_controladores(self.red) if crear_controladores else []
        for c in self.controladores:
            c.detectores = {g: [d for d in self.detectores if d.inter == c.inter and d.grupo == g] for g in c.grupos}
        self.registrar_historial = registrar_historial   # se apaga en los experimentos largos para ahorrar memoria
        self.historial = []    # por paso: vehículos, luces y estado de cada controlador (para la animación)
        self.serie = []        # por paso: indicadores globales (para gráficas)

    def _llegadas(self):
        for (inter, acc), cola in self.cola_externa.items():
            if self.rng.random() < self.p_llegada.get((inter, acc), 0.0):
                cola.append(self.t)
            primera = self.red.inter[inter].entrada[acc][0]
            if cola and primera not in self.ocupadas:
                ruta, destino = self.red.construir_ruta(inter, acc, self.rng)
                self.contador_id += 1
                v = AgenteVehiculo(self.contador_id, (inter, acc), destino, ruta, self.red, cola.popleft(), self.t)
                self.activos.append(v)
                self.ocupadas.add(primera)
                self.creados += 1

    def step(self):
        self.t += 1
        # 1) Controladores: deciden la fase con lo que midieron los detectores en el paso anterior
        for c in self.controladores:
            c.step(self)
        # 2) Vehículos: primero los más cercanos a su salida
        for v in sorted(self.activos, key=lambda v: v.celdas_restantes):
            v.step(self.ocupadas, self.t)
        self.terminados += [v for v in self.activos if v.estado == AgenteVehiculo.TERMINADO]
        self.activos = [v for v in self.activos if v.estado != AgenteVehiculo.TERMINADO]
        # 3) Llegadas nuevas
        self._llegadas()
        # 4) Detectores miden el estado resultante
        self.mapa = {v.celda: v for v in self.activos}
        for d in self.detectores:
            d.medir(self.mapa)
        # 5) Verificación de no colisión
        self.colisiones += len(self.activos) - len(self.mapa)
        # 6) Registro
        if self.registrar_historial:
            self.historial.append({
                "t": self.t,
                "veh": [(v.pos[0], v.pos[1], v.estado) for v in self.activos],
                "luces": {(c.inter, g): c.luz(g) for c in self.controladores for g in c.grupos},
                # fase, grupo de la fase, segundos en la fase y prioridad H de cada grupo (lo que "ve" el controlador)
                "ctrl": {c.inter: (c.fase, c.grupo_fase, c.t_fase,
                                   {g: prioridad_grupo(c.detectores[g]) for g in c.grupos}) for c in self.controladores},
                "terminados": len(self.terminados),
            })
        est = Counter(v.estado for v in self.activos)
        self.serie.append({"t": self.t, "en_red": len(self.activos), "detenidos": est["detenido"],
                           "esperando": est["esperando"], "fila_total": sum(d.fila for d in self.detectores),
                           "terminados": len(self.terminados)})

    def ejecutar(self, pasos):
        for _ in range(pasos):
            self.step()
        return self

    def resumen(self, desde=0):
        """Métricas de la corrida para comparar controladores.
        `desde`: pasos de calentamiento que se excluyen (la red arranca vacía y no es representativa)."""
        T = [v for v in self.terminados if v.t_llegada >= desde]     # vehículos que llegaron dentro de la ventana medida
        serie = [x for x in self.serie if x["t"] > desde]
        n_obs = max(1, self.t - desde)
        return {
            "completaron": sum(1 for v in self.terminados if v.t_salida > desde),
            "espera_media_s": float(np.mean([v.tiempo_espera_total() for v in T])) if T else 0.0,
            "detenido_media_s": float(np.mean([v.pasos_detenido for v in T])) if T else 0.0,   # solo como primero de la fila en rojo
            "viaje_medio_s": float(np.mean([v.t_salida - v.t_llegada for v in T])) if T else 0.0,
            "fila_media": float(np.mean([x["fila_total"] for x in serie])) / len(self.detectores) if serie else 0.0,
            "fila_max": max(max(d.serie_fila[desde:], default=0) for d in self.detectores),
            "volumen_vph": sum(sum(d.serie_n[desde:]) for d in self.detectores) / n_obs * 3600,
            "ocupacion_media_%": float(np.mean([100 * sum(d.serie_ocup[desde:]) / n_obs for d in self.detectores])),
            "en_fila_externa": sum(len(c) for c in self.cola_externa.values()),
            "cambios_fase": sum(len(c.cambios) for c in self.controladores),
            "colisiones": self.colisiones,
        }

# ---- cell 19
# @title
# ===== Prueba 1: controlador de tiempos fijos =====
class _Reloj:            # simulación mínima: solo lleva el paso actual
    t = 0

reloj, ctrl = _Reloj(), ControladorSemaforico("X", ["A", "B"], {"A": 20, "B": 10})
fases = []
for _ in range(400):
    reloj.t += 1
    ctrl.step(reloj)
    fases.append((ctrl.fase, ctrl.grupo_fase))

# Agrupa pasos consecutivos con la misma fase y mide su duración
bloques, actual, largo = [], fases[0], 0
for f in fases:
    if f == actual:
        largo += 1
    else:
        bloques.append((actual, largo)); actual, largo = f, 1
bloques = bloques[1:]     # el primer bloque está incompleto (arrancó a la mitad)

esperado = {(VERDE, "A"): 20, (AMARILLO, "A"): 3, (TODO_ROJO, None): 2, (VERDE, "B"): 10, (AMARILLO, "B"): 3}
for (fase, dur) in bloques:
    assert dur == esperado[fase], f"{fase} duró {dur}, se esperaba {esperado[fase]}"
orden = [f for f, _ in bloques[:6]]
for a, b in zip(orden, orden[1:]):
    assert (a[0], b[0]) in {(VERDE, AMARILLO), (AMARILLO, TODO_ROJO), (TODO_ROJO, VERDE)}, f"transición inválida {a} -> {b}"
ciclo = 20 + 3 + 2 + 10 + 3 + 2
nombres = [fase if grupo is None else f"{fase} {grupo}" for fase, grupo in orden]
print("Secuencia:", " → ".join(nombres))
print(f"Ciclo = {ciclo} s; verde A = 20, verde B = 10, amarillo = 3, todo rojo = 2  ✔")

# ---- cell 20
# @title
# ===== Prueba 2: detector con un solo vehículo (situación controlada) =====
sim_d = SimulacionCorredor(demanda_vph={k: 0 for k in DEMANDA_BASE_VPH})   # sin llegadas aleatorias
c02 = next(c for c in sim_d.controladores if c.inter == "I02")
c02.verde["EO"] = 10_000                     # García Roel en verde "para siempre" -> Junco (NS) en rojo

ruta, destino = sim_d.red.construir_ruta("I02", "NO", sim_d.rng)
v = AgenteVehiculo(1, ("I02", "NO"), destino, ruta, sim_d.red, 0, 0)
sim_d.activos.append(v); sim_d.ocupadas.add(v.celda)
det = next(d for d in sim_d.detectores if d.id == "D-I02-NO")

largo_carril = len(det.carril)                     # LARGO_CARRIL celdas: avanza 1 por paso y llega a la línea de alto en el paso LARGO_CARRIL - 1
PASOS = 40
sim_d.ejecutar(PASOS)
entra_zona = largo_carril - LARGO_ZONA             # paso en que pisa la primera celda de la zona
en_zona = PASOS - entra_zona + 1                   # desde ese paso hasta el 40, la zona está ocupada
assert v.celda == det.carril[-1] and v.estado == "detenido", "el vehículo debía esperar en la línea de alto"
assert det.N_total == 1, f"N debía ser 1 y fue {det.N_total}"
assert det.T_ocupado_total == en_zona, f"T_ocupado {det.T_ocupado_total} != {en_zona}"
assert abs(det.ocupacion_total() - 100 * en_zona / PASOS) < 1e-9
assert det.fila == 1 and det.espera == v.espera_actual == PASOS - (largo_carril - 1)
print(f"Tras {PASOS} pasos en rojo: N = {det.N_total}, T_ocupado = {det.T_ocupado_total}, "
      f"O = {det.ocupacion_total():.1f}%, V = {det.volumen_total():.0f} veh/h, fila = {det.fila}, espera = {det.espera}  ✔")

# Ahora se le da verde a Junco: el vehículo debe arrancar y la zona quedar libre
c02.verde["EO"] = 1
for _ in range(15):
    sim_d.step()
assert v.idx > largo_carril - 1 and det.fila == 0 and det.N_total == 1
print(f"Al recibir verde arrancó; la zona quedó libre y N sigue en 1 (no se contó dos veces)  ✔")

# ---- cell 21
# @title
# ===== Prueba 3: integración con tráfico completo (se reutiliza para la heurística en la Prueba 7) =====
def verificar_integracion(sim, pasos, mostrar_detectores=True):
    cruces_por_luz, reanudaciones, salidas_acum, cruces = Counter(), 0, [], 0
    for _ in range(pasos):
        antes = {v.id: (v.celda, v.estado) for v in sim.activos}
        sim.step()
        for v in sim.activos + sim.terminados[-30:]:
            if v.id not in antes:
                continue
            celda_antes, estado_antes = antes[v.id]
            c = sim.red.celdas[celda_antes]
            if c.linea_alto and v.celda != celda_antes:            # cruzó una línea de alto en este paso
                cruces += 1
                cruces_por_luz[(c.semaforo.fase, c.semaforo.grupo_fase == c.grupo)] += 1
            if estado_antes == "detenido" and v.estado == "avanzando":
                reanudaciones += 1
        salidas_acum.append(len(sim.terminados))

    en_zonas = sum(1 for d in sim.detectores for c in d.zona if c in sim.mapa)
    no_en_verde = sum(n for (fase, propio), n in cruces_por_luz.items() if not (fase == VERDE and propio))

    print(f"Pasos: {sim.t} | creados: {sim.creados} | terminados: {len(sim.terminados)} | activos: {len(sim.activos)}")
    print(f"Cruces de línea de alto: {cruces} (en verde propio: {cruces_por_luz[(VERDE, True)]}, en otra luz: {no_en_verde})")
    print(f"Arranques al recibir verde: {reanudaciones} | colisiones: {sim.colisiones}")
    print(f"Cambios de fase: " + ", ".join(f"{c.inter} {len(c.cambios)}" for c in sim.controladores))

    assert sim.colisiones == 0, "dos vehículos compartieron celda"
    assert no_en_verde == 0, "un vehículo cruzó sin tener verde"
    assert reanudaciones > 0, "los vehículos no reanudan al cambiar a verde"
    assert sim.creados == len(sim.terminados) + len(sim.activos), "se perdió algún vehículo"
    assert salidas_acum[-1] - salidas_acum[-301] > 0, "la red se bloqueó"
    # Conservación en los detectores: todo lo que entró a una zona, o ya cruzó, o sigue dentro
    assert sum(d.N_total for d in sim.detectores) == cruces + en_zonas, "los conteos de los detectores no cuadran"
    print("✔ Vehículos, semáforos y detectores cumplen las reglas.\n")

    if mostrar_detectores:
        print(f"{'Detector':<11} {'Grupo':<6} {'V (veh/h)':>9} {'O (%)':>6} {'Fila máx':>8}")
        for d in sim.detectores:
            print(f"{d.id:<11} {d.grupo:<6} {d.volumen_total():>9.0f} {d.ocupacion_total():>6.1f} {d.fila_max:>8}")
    print("\nResumen:", {k: round(v, 1) if isinstance(v, float) else v for k, v in sim.resumen().items()})
    return sim

sim = verificar_integracion(SimulacionCorredor(factor_demanda=0.4), pasos=1800)

# ---- cell 22
# @title
# ===== Prueba 4: los tiempos de verde son parámetros que sí cambian el comportamiento =====
def ciclos_I02(tiempos_i02, pasos=600):
    t = {k: dict(v) for k, v in TIEMPOS_VERDE.items()}
    t["I02"] = tiempos_i02
    s = SimulacionCorredor(factor_demanda=0.4, crear_controladores=lambda red: crear_controladores_fijos(red, t)).ejecutar(pasos)
    c = next(c for c in s.controladores if c.inter == "I02")
    return len(c.cambios), Counter(g for g, _ in c.duracion_verdes), s.resumen()

for tiempos in ({"EO": 15, "NS": 15}, {"EO": 30, "NS": 30}, {"EO": 45, "NS": 15}):
    n, verdes, r = ciclos_I02(tiempos)
    print(f"I02 {tiempos}: {n:>3} cambios de fase | completaron {r['completaron']} | espera media {r['espera_media_s']:.1f} s")

# ---- cell 23
# @title
# ===== Prueba 5: la función de prioridad y las reglas de decisión =====
base = dict(V=300, O=40, Q=3, E=60)
h0 = prioridad_carril(**base)
for var, mas in [("V", 600), ("O", 80), ("Q", 6), ("E", 120)]:
    assert prioridad_carril(**{**base, var: mas}) > h0, f"más {var} debería dar más prioridad"
assert prioridad_carril(0, 0, 0, 0) == 0
print(f"h(V=300, O=40%, Q=3, E=60 s) = {h0:.3f}; aumentar cualquier variable aumenta la prioridad  ✔")

casos = [   # (t_verde, H_verde, H_rojo) -> decisión esperada
    ((5, 0.0, 2.0),   (False, "H1 verde mínimo")),
    ((30, 1.0, 0.0),  (False, "H2 sin demanda en rojo")),
    ((80, 1.0, 0.0),  (False, "H2 sin demanda en rojo")),     # aunque pase G_MAX, si nadie espera no cambia
    ((50, 2.0, 0.3),  (True,  "H3 verde máximo")),
    ((20, 0.5, 0.65), (True,  "H4 mayor prioridad")),
    ((20, 0.5, 0.55), (False, "mantener")),                   # diferencia menor que el margen δ
]
for args, esperado in casos:
    assert decidir_cambio(*args) == esperado, f"{args}: {decidir_cambio(*args)} != {esperado}"
    print(f"t_verde={args[0]:>2}, H_verde={args[1]:.2f}, H_rojo={args[2]:.2f} -> {esperado[1]:<24} cambiar={esperado[0]}")
print("✔ Reglas H1–H4 correctas.")

# ---- cell 24
# @title
# ===== Prueba 6: escenarios sencillos en I02 (solo llega tráfico por Junco de la Vega) =====
# Sin tráfico en García Roel, el verde fijo se desperdicia la mitad del tiempo;
# la heurística debería pasar el verde a Junco y quedarse ahí (regla H2).
solo_junco = {k: 0 for k in DEMANDA_BASE_VPH}
solo_junco[("I02", "NO")], solo_junco[("I02", "SE")] = 400, 200

def junco(crear):
    s = SimulacionCorredor(demanda_vph=solo_junco, semilla=7, crear_controladores=crear).ejecutar(900)
    c = next(c for c in s.controladores if c.inter == "I02")
    return s, c

for nombre, crear in [("Fijo", crear_controladores_fijos), ("Heurística", crear_controladores_heuristicos)]:
    s, c = junco(crear)
    r = s.resumen()
    print(f"{nombre:<11} completaron {r['completaron']:>3} | espera media {r['espera_media_s']:5.1f} s | "
          f"fila máx {r['fila_max']:>2} | cambios de fase en I02: {len(c.cambios)}")
    if nombre == "Heurística":
        assert len(c.cambios) <= 4, "sin demanda contraria, la heurística debía quedarse en verde para Junco"
        print("   decisiones:", [(t, m) for t, m, *_ in c.decisiones])
        esp_heur = r["espera_media_s"]
    else:
        esp_fijo = r["espera_media_s"]
assert esp_heur < esp_fijo
print("✔ La heurística detecta que García Roel está vacía y deja el verde a Junco.\n")

# Inanición: García Roel muy cargada y Junco casi vacío. Junco debe recibir verde en un tiempo acotado.
cargado = dict(DEMANDA_BASE_VPH); cargado[("I02", "NO")], cargado[("I02", "SE")] = 40, 40
s = SimulacionCorredor(demanda_vph=cargado, factor_demanda=0.4, semilla=7,
                       crear_controladores=crear_controladores_heuristicos).ejecutar(1800)
junco_v = [v for v in s.terminados if v.origen in (("I02", "NO"), ("I02", "SE"))]
peor = max(v.pasos_detenido for v in junco_v)
cota = G_MAX + 2 * (AMARILLO_S + TODO_ROJO_S)
print(f"Vehículos de Junco: {len(junco_v)} | mayor tiempo detenido en la línea: {peor} s (cota teórica {cota} s)")
assert peor <= cota, "un vehículo de Junco esperó más que la cota: hay inanición"
print("✔ Ningún vehículo de Junco se queda sin verde, aunque su demanda sea muy baja.")

# ---- cell 25
# @title
# ===== Prueba 7: integración con la heurística (mismas reglas de seguridad que la Prueba 3) =====
sim_h = verificar_integracion(SimulacionCorredor(factor_demanda=0.4, crear_controladores=crear_controladores_heuristicos),
                              pasos=1800, mostrar_detectores=False)
for c in sim_h.controladores:
    motivos = Counter(m for _, m, *_ in c.decisiones)
    verdes = [d for _, d in c.duracion_verdes]
    print(f"{c.inter}: {len(c.decisiones)} verdes terminados {dict(motivos)} | "
          f"duración del verde: mín {min(verdes)} s, media {np.mean(verdes):.0f} s, máx {max(verdes)} s")
    assert min(verdes) >= G_MIN, "un verde duró menos que G_MIN"
    # Cada decisión corresponde a un verde terminado. Los cortados por H3 duran G_MAX, o un poco más si al llegar
    # a G_MAX nadie esperaba en rojo (H2 lo mantiene) y alguien llegó después. Nunca menos de G_MAX.
    assert all(d >= G_MAX for (_, m, *_), (_, d) in zip(c.decisiones, c.duracion_verdes) if m == "H3 verde máximo")
    assert all(d < G_MAX or m == "H3 verde máximo" for (_, m, *_), (_, d) in zip(c.decisiones, c.duracion_verdes)), \
        "un verde llegó a G_MAX y no se cortó por H3"
print("✔ La heurística respeta verde mínimo, verde máximo y las fases de seguridad.")

# ---- cell 27
# @title
# ===== 8. Escenarios de demanda =====
# Selector: escenario que se muestra en el detalle (y después en la animación)
ESCENARIO = "media"          # "baja" | "media" | "desbalanceada"

SEMILLAS = [11, 22, 33, 44, 55]    # las mismas para todos los controladores
PASOS_EXPERIMENTO = 3600           # 1 hora simulada
CALENTAMIENTO = 300                # segundos iniciales que no se miden

EJE_GARCIA_ROEL = {("I01", "DE"), ("I06", "NE")}     # entradas externas del eje Este–Oeste del corredor

ESCENARIOS = {
    "baja":          {"nombre": "A. Demanda baja",          "eje": 0.20, "transversal": 0.20},
    "media":         {"nombre": "B. Demanda media",         "eje": 0.40, "transversal": 0.40},
    "desbalanceada": {"nombre": "C. Demanda desbalanceada", "eje": 0.70, "transversal": 0.15},
}
CONTROLADORES = {"Fijo": crear_controladores_fijos, "Heurística": crear_controladores_heuristicos}

def demanda_escenario(clave):
    e = ESCENARIOS[clave]
    return {k: v * (e["eje"] if k in EJE_GARCIA_ROEL else e["transversal"]) for k, v in DEMANDA_BASE_VPH.items()}

print(f"{'Escenario':<26} {'Eje (veh/h)':>11} {'Transv. (veh/h)':>15} {'Total':>7}")
for clave, e in ESCENARIOS.items():
    d = demanda_escenario(clave)
    eje = sum(v for k, v in d.items() if k in EJE_GARCIA_ROEL)
    print(f"{e['nombre']:<26} {eje:>11.0f} {sum(d.values()) - eje:>15.0f} {sum(d.values()):>7.0f}")

# ---- cell 29
# @title
# ===== Q1. Agente controlador Q-Learning =====
# Hiperparámetros: se fijan UNA vez, antes de ver resultados, y son los mismos en las 3 intersecciones.
DECISION_S = 5              # el agente decide cada 5 s (después del verde mínimo)
ALFA_MIN = 0.1              # tasa de aprendizaje: 1/n(s,a) al principio, nunca menor que 0.1
GAMMA = 0.9                 # descuento por cada bloque de 5 s
EPS_INICIAL, EPS_FINAL = 0.30, 0.02   # exploración ε-greedy, decae linealmente durante el entrenamiento
P_GUIA = 0.5                # exploración guiada: al explorar, la mitad de las veces se sigue a la heurística
LAMBDA_EQ = 0.5             # peso del término de equidad
LAMBDA_CAMBIO = 1.0         # penalización por cada cambio de fase
E_EQ_REF = 60.0             # 60 s de espera del peor carril = 1 punto de castigo (× λ_eq) por segundo
UMBRAL_SPILLBACK = 8        # fila (de 10 celdas) en el acceso vecino a partir de la cual se considera "llena"
MANTENER, CAMBIAR = 0, 1

# Cortes de discretización (fijados con el significado de cada medición, no con el desempeño)
CORTES_Q = (1, 3)           # fila máx. del grupo:   0 | 1-2 | >=3
CORTES_O = (35, 65)         # ocupación media (%):   <35 | 35-65 | >65
CORTES_V = (600,)           # volumen del grupo:     <600 | >=600 veh/h
CORTES_T = (20, 35)         # segundos de verde:     10-19 | 20-34 | >=35
CORTES_H = (-DELTA, DELTA)  # H_rojo - H_verde:      verde manda | empate | rojo manda

# Detectores de la intersección VECINA que reciben el tráfico que sale de cada intersección (por los ENLACES)
VECINOS = {i: [f"D-{ib}-{eb}" for (ia, _), (ib, eb) in ENLACES.items() if ia == i] for i in ("I01", "I02", "I06")}


def nivel(x, cortes):
    """Índice del intervalo en que cae x: 0, 1, ..., len(cortes)."""
    return int(np.searchsorted(cortes, x, side="right"))


class TablaQ:
    """Tabla Q de un agente: estado (tupla) -> [Q(s, mantener), Q(s, cambiar)]. Se inicia en 0."""
    def __init__(self):
        self.q, self.n = {}, {}

    def valores(self, s):
        return self.q.get(s, (0.0, 0.0))

    def visitas(self, s):
        return self.n.get(s, (0, 0))

    def actualizar(self, s, a, objetivo):
        q, n = list(self.valores(s)), list(self.visitas(s))
        n[a] += 1
        alfa = max(ALFA_MIN, 1.0 / n[a])
        q[a] += alfa * (objetivo - q[a])
        self.q[s], self.n[s] = tuple(q), tuple(n)

    def __len__(self):
        return len(self.q)


class ControladorQ(ControladorHeuristico):
    """Agente Q-Learning de una intersección.
    - Hereda fases, amarillo, todo rojo y verificación de seguridad (no se tocan).
    - Hereda de la heurística el cálculo de H (para la exploración guiada y la variable H del estado).
    - Solo cambia `terminar_verde`: en cada punto de decisión elige mantener o cambiar con su tabla Q."""

    def __init__(self, *args, tabla=None, entrenar=False, epsilon=0.0, guiada=True, usar_H=True,
                 rng=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.tabla = tabla if tabla is not None else TablaQ()
        self.entrenar, self.epsilon = entrenar, epsilon
        self.guiada, self.usar_H = guiada, usar_H
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._pendiente = None          # (estado, acción) de la última decisión, esperando su recompensa
        self._r_acum, self._pasos = 0.0, 0
        self.recompensa_total = 0.0
        self.n_decisiones = self.n_heuristica = 0
        self.acciones = Counter()       # motivo de cada decisión: aprendida, explora, H1, H3...

    # ---------- percepción: estado discreto con V, O y Q de los detectores ----------
    def _nivel_grupo(self, grupo):
        ds = self.detectores[grupo]
        Q = max(d.fila for d in ds)
        O = float(np.mean([d.ocupacion() for d in ds]))
        V = sum(d.volumen() for d in ds)
        return nivel(Q, CORTES_Q), nivel(O, CORTES_O), nivel(V, CORTES_V)

    def _spillback(self, sim):
        vec = [d for d in sim.detectores if d.id in VECINOS[self.inter]]
        return int(any(d.fila >= UMBRAL_SPILLBACK for d in vec))

    def estado(self, sim):
        verde = self.grupo_fase
        rojo = next(g for g in self.grupos if g != verde)
        s = (self.grupos.index(verde), *self._nivel_grupo(verde), *self._nivel_grupo(rojo),
             nivel(self.t_fase, CORTES_T), self._spillback(sim))
        if self.usar_H:
            s += (nivel(self.H(rojo) - self.H(verde), CORTES_H),)
        return s

    # ---------- recompensa (se acumula en cada paso) ----------
    def recompensa_paso(self):
        ds = [d for g in self.grupos for d in self.detectores[g]]
        fila = sum(d.fila for d in ds) / LARGO_CARRIL
        equidad = max(d.espera_max for d in ds) / E_EQ_REF
        return -(fila + LAMBDA_EQ * equidad)

    def step(self, sim):
        fase_antes = self.i_fase
        super().step(sim)
        r = self.recompensa_paso()
        if self.i_fase != fase_antes and self.fase == AMARILLO:     # acaba de terminar un verde
            r -= LAMBDA_CAMBIO
        self._r_acum += (GAMMA ** (self._pasos / DECISION_S)) * r
        self._pasos += 1
        self.recompensa_total += r

    # ---------- decisión ----------
    def _accion_heuristica(self, H_verde, H_rojo):
        return CAMBIAR if (H_rojo > 0 and H_rojo > H_verde + self.delta) else MANTENER

    def _cerrar_transicion(self, s_nuevo):
        """Actualiza Q de la decisión anterior con lo que se acumuló desde entonces (Q-learning, SMDP)."""
        if self._pendiente is not None and self.entrenar:
            s, a = self._pendiente
            descuento = GAMMA ** (self._pasos / DECISION_S)
            objetivo = self._r_acum + descuento * max(self.tabla.valores(s_nuevo))
            self.tabla.actualizar(s, a, objetivo)
        self._r_acum, self._pasos = 0.0, 0

    def terminar_verde(self, sim):
        t = self.t_fase
        actual = self.grupo_fase
        otro = next(g for g in self.grupos if g != actual)
        H_verde, H_rojo = self.H(actual), self.H(otro)
        self.serie_H.append((sim.t, {actual: H_verde, otro: H_rojo}))

        # Restricciones duras heredadas de la heurística (no las aprende: son de seguridad/servicio)
        if t < self.g_min:
            return False                                      # H1 verde mínimo
        forzado = H_rojo > 0 and t >= self.g_max             # H3 verde máximo (solo si alguien espera)
        if not forzado and (t - self.g_min) % DECISION_S != 0:
            return False                                      # entre puntos de decisión se mantiene

        s = self.estado(sim)
        self._cerrar_transicion(s)
        if forzado:
            a, motivo = CAMBIAR, "H3 verde máximo"
        elif self.entrenar and self.rng.random() < self.epsilon:
            if self.guiada and self.rng.random() < P_GUIA:
                a, motivo = self._accion_heuristica(H_verde, H_rojo), "explora (heurística)"
            else:
                a, motivo = int(self.rng.integers(2)), "explora (azar)"
        else:
            q, n = self.tabla.valores(s), self.tabla.visitas(s)
            if min(n) == 0:                                   # alguna acción nunca se probó en este estado:
                if self.guiada:                               # su Q (= 0) no significa nada todavía
                    a, motivo = self._accion_heuristica(H_verde, H_rojo), "sin experiencia -> heurística"
                    self.n_heuristica += 1
                elif max(n) == 0:
                    a, motivo = int(self.rng.integers(2)), "sin experiencia -> azar"
                else:
                    a, motivo = int(np.argmin(n)), "sin experiencia -> prueba la otra"
            else:
                a, motivo = int(np.argmax(q)), "aprendida"
        self._pendiente = (s, a)
        self.n_decisiones += 1
        self.acciones[motivo] += 1
        if a == CAMBIAR:
            self.decisiones.append((sim.t, motivo, H_verde, H_rojo))
        return a == CAMBIAR


# --- Entrenamiento: 30 episodios de 1 hora, semillas distintas a las de evaluación ---
EPISODIOS = 30
SEMILLA_ENTRENAMIENTO = 1000          # episodio k usa la semilla 1000 + k (las de evaluación son 11-55)
ORDEN_ESCENARIOS = ["baja", "media", "desbalanceada"]   # se intercalan: 10 episodios de cada uno

VARIANTES_Q = {   # para verificar si usar la heurística realmente cambia algo
    "Q puro":             {"guiada": False, "usar_H": False},
    "Q + guía":           {"guiada": True,  "usar_H": False},
    "Q + H en estado":    {"guiada": False, "usar_H": True},
    "Q + guía + H":       {"guiada": True,  "usar_H": True},
}


def crear_controladores_q(tablas, entrenar=False, epsilon=0.0, guiada=True, usar_H=True, rng=None):
    """Fábrica para SimulacionCorredor: un ControladorQ por intersección, cada uno con SU tabla."""
    def crear(red):
        ctrls = []
        for nombre, I in red.inter.items():
            q = ControladorQ(nombre, list(TIEMPOS_VERDE[nombre]), TIEMPOS_VERDE[nombre], tabla=tablas[nombre],
                             entrenar=entrenar, epsilon=epsilon, guiada=guiada, usar_H=usar_H, rng=rng)
            for cids in I.entrada.values():
                red.celdas[cids[-1]].semaforo = q
            ctrls.append(q)
        return ctrls
    return crear


def entrenar_q(guiada=True, usar_H=True, episodios=EPISODIOS, semilla=SEMILLA_ENTRENAMIENTO, verbose=False):
    """Entrena una tabla Q por intersección. Devuelve las tablas y la curva de aprendizaje."""
    tablas = {i: TablaQ() for i in ("I01", "I02", "I06")}
    rng = np.random.default_rng(semilla)
    curva = []
    for k in range(episodios):
        eps = EPS_INICIAL + (EPS_FINAL - EPS_INICIAL) * k / max(1, episodios - 1)
        clave = ORDEN_ESCENARIOS[k % len(ORDEN_ESCENARIOS)]
        sim = SimulacionCorredor(demanda_vph=demanda_escenario(clave), semilla=semilla + k, registrar_historial=False,
                                 crear_controladores=crear_controladores_q(tablas, True, eps, guiada, usar_H, rng))
        sim.ejecutar(PASOS_EXPERIMENTO)
        r = sim.resumen(desde=CALENTAMIENTO)
        curva.append({"episodio": k + 1, "escenario": clave, "epsilon": eps,
                      "recompensa": sum(c.recompensa_total for c in sim.controladores) / PASOS_EXPERIMENTO,
                      "espera_media_s": r["espera_media_s"],
                      "estados": {c.inter: len(c.tabla) for c in sim.controladores}})
        if verbose:
            print(f"  ep {k+1:>2} {clave:<13} ε={eps:.2f}  recompensa/s={curva[-1]['recompensa']:7.3f}  "
                  f"espera={r['espera_media_s']:5.1f} s  estados={curva[-1]['estados']}")
    return tablas, pd.DataFrame(curva)

# ---- cell 31
# @title
# ===== Q2. Entrenamiento del sistema multiagente (30 episodios, ~30 s) =====
import time
inicio = time.time()
TABLAS_Q, CURVA_Q = entrenar_q(guiada=True, usar_H=True, verbose=True)
print(f"\nEntrenamiento: {EPISODIOS} episodios en {time.time() - inicio:.0f} s")
for i, t in TABLAS_Q.items():
    print(f"  {i}: {len(t)} estados visitados")

# El agente entrenado (tabla congelada) se agrega a la comparación con el fijo y la heurística
CONTROLADORES["Q-Learning"] = crear_controladores_q(TABLAS_Q, guiada=True, usar_H=True)

# Referencia: la heurística con las MISMAS semillas de entrenamiento, para ver la curva contra algo
CURVA_Q["espera_heuristica_s"] = [
    SimulacionCorredor(demanda_vph=demanda_escenario(e), semilla=SEMILLA_ENTRENAMIENTO + k, registrar_historial=False,
                       crear_controladores=crear_controladores_heuristicos).ejecutar(PASOS_EXPERIMENTO)
    .resumen(desde=CALENTAMIENTO)["espera_media_s"]
    for k, e in zip(range(EPISODIOS), CURVA_Q["escenario"])]

# Curva de aprendizaje: un panel por escenario (cada uno tiene 10 episodios)
COLOR_CTRL = {"Fijo": "#2a78d6", "Heurística": "#eb6834", "Q-Learning": "#00a080"}
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), facecolor="#fcfcfb", sharey=False)
for ax, clave in zip(axes, ORDEN_ESCENARIOS):
    sub = CURVA_Q[CURVA_Q.escenario == clave]
    ax.plot(sub.episodio, sub.espera_media_s, "-o", color=COLOR_CTRL["Q-Learning"], lw=2, ms=6, label="Q-Learning (entrenando)")
    ax.plot(sub.episodio, sub.espera_heuristica_s, "--", color=COLOR_CTRL["Heurística"], lw=2, label="Heurística (misma semilla)")
    ax.set_facecolor("#fcfcfb"); ax.grid(axis="y", color="#e1e0d9"); ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.tick_params(colors="#898781", labelsize=8.5, length=0)
    ax.set_title(ESCENARIOS[clave]["nombre"], fontsize=10.5, loc="left")
    ax.set_xlabel("episodio", fontsize=8.5, color="#898781")
axes[0].set_ylabel("espera promedio (s)", fontsize=8.5, color="#898781")
axes[0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Curva de aprendizaje: espera por episodio mientras explora (ε baja de 0.30 a 0.02)",
             x=0.01, ha="left", fontsize=12)
plt.tight_layout(); plt.close("all")

# ---- cell 33
# @title
# ===== Pruebas 8–10: agentes Q-Learning =====
# --- Prueba 8: funciones ---
assert [nivel(x, CORTES_Q) for x in (0, 1, 2, 3, 10)] == [0, 1, 1, 2, 2]
assert [nivel(x, CORTES_O) for x in (0, 34.9, 35, 65, 65.1)] == [0, 0, 1, 2, 2]
assert [nivel(x, CORTES_T) for x in (10, 19, 20, 35, 50)] == [0, 0, 1, 2, 2]
t = TablaQ()
t.actualizar("s", CAMBIAR, -4.0); assert t.valores("s") == (0.0, -4.0)      # 1a visita: α = 1
t.actualizar("s", CAMBIAR, -2.0); assert t.valores("s") == (0.0, -3.0)      # 2a visita: α = 1/2
for _ in range(20):
    t.actualizar("s", CAMBIAR, 0.0)
# visitas 3 a 10: α = 1/n (q se multiplica por (n-1)/n -> 2/10); visitas 11 a 22: α = 0.1 (× 0.9 cada una)
assert t.visitas("s") == (0, 22) and abs(t.valores("s")[1] - (-3.0 * 2 / 10 * 0.9 ** 12)) < 1e-9
assert VECINOS == {"I01": ["D-I02-SO"], "I02": ["D-I01-GR", "D-I06-SO"], "I06": ["D-I02-NE"]}
print("Prueba 8: discretización, actualización de Q (α = max(0.1, 1/n)) y vecinos correctos  ✔\n")

# --- Prueba 9: integración con el agente entrenado ---
copia = {i: dict(t.q) for i, t in TABLAS_Q.items()}
sim_q = verificar_integracion(SimulacionCorredor(factor_demanda=0.4, crear_controladores=CONTROLADORES["Q-Learning"]),
                              pasos=1800, mostrar_detectores=False)
for c in sim_q.controladores:
    verdes = [d for _, d in c.duracion_verdes]
    print(f"{c.inter}: {len(verdes)} verdes | duración mín {min(verdes)} s, media {np.mean(verdes):.0f} s, máx {max(verdes)} s"
          f" | decisiones: {dict(c.acciones)}")
    assert min(verdes) >= G_MIN, "un verde duró menos que G_MIN"
    for (_, motivo, *_), (_, d) in zip(c.decisiones, c.duracion_verdes):
        if motivo == "H3 verde máximo":   # corte forzado: en G_MAX, o después si el rojo no tenía demanda (H2)
            assert d >= G_MAX, "un corte por verde máximo ocurrió antes de G_MAX"
        else:                              # decisión del agente: solo en los puntos de decisión
            assert (d - G_MIN) % DECISION_S == 0, f"verde de {d} s fuera de un punto de decisión"
assert all(TABLAS_Q[i].q == copia[i] for i in TABLAS_Q), "la tabla Q cambió durante la evaluación"
print("✔ El agente Q respeta verde mínimo, verde máximo, puntos de decisión y no aprende durante la evaluación.\n")

# --- Prueba 10: sin inanición (mismo escenario que la Prueba 6) ---
s = SimulacionCorredor(demanda_vph=cargado, factor_demanda=0.4, semilla=7,
                       crear_controladores=CONTROLADORES["Q-Learning"]).ejecutar(1800)
junco_v = [v for v in s.terminados if v.origen in (("I02", "NO"), ("I02", "SE"))]
peor = max(v.pasos_detenido for v in junco_v)
print(f"Vehículos de Junco: {len(junco_v)} | mayor tiempo detenido en la línea: {peor} s (cota teórica {cota} s)")
assert peor <= cota, "un vehículo de Junco esperó más que la cota: hay inanición"
print("✔ Con Q-Learning tampoco hay inanición: G_MAX sigue siendo una restricción dura.")

# ---- cell 35
# @title
# ===== 9. Experimentos: 3 escenarios × 3 controladores (fijo, heurística, Q-Learning) × 5 semillas =====
GRUPOS_EO = {"EO", "SO-NE"}       # grupos Este–Oeste de cada intersección (el resto es Norte–Sur)

def correr(clave, controlador, semilla):
    sim = SimulacionCorredor(demanda_vph=demanda_escenario(clave), semilla=semilla, registrar_historial=False,
                             crear_controladores=CONTROLADORES[controlador]).ejecutar(PASOS_EXPERIMENTO)
    fila = {"escenario": clave, "controlador": controlador, "semilla": semilla, **sim.resumen(desde=CALENTAMIENTO)}
    T = [v for v in sim.terminados if v.t_llegada >= CALENTAMIENTO]
    eje = [v.tiempo_espera_total() for v in T if v.origen in EJE_GARCIA_ROEL]
    trv = [v.tiempo_espera_total() for v in T if v.origen not in EJE_GARCIA_ROEL]
    fila["espera_eje_s"] = float(np.mean(eje)) if eje else 0.0
    fila["espera_transversal_s"] = float(np.mean(trv)) if trv else 0.0
    for (i, a) in DEMANDA_BASE_VPH:          # espera promedio por entrada externa
        vs = [v.tiempo_espera_total() for v in T if v.origen == (i, a)]
        fila[f"espera_{i}_{a}"] = float(np.mean(vs)) if vs else float("nan")
    n_obs = PASOS_EXPERIMENTO - CALENTAMIENTO
    fila["volumen_EO_vph"] = sum(sum(d.serie_n[CALENTAMIENTO:]) for d in sim.detectores if d.grupo in GRUPOS_EO) / n_obs * 3600
    fila["volumen_NS_vph"] = sum(sum(d.serie_n[CALENTAMIENTO:]) for d in sim.detectores if d.grupo not in GRUPOS_EO) / n_obs * 3600
    verdes = [(g, dur) for c in sim.controladores for g, dur in c.duracion_verdes]
    fila["verde_medio_EO_s"] = float(np.mean([d for g, d in verdes if g in GRUPOS_EO]))
    fila["verde_medio_NS_s"] = float(np.mean([d for g, d in verdes if g not in GRUPOS_EO]))
    return fila, sim

inicio = time.time()
filas, simulaciones = [], {}
for clave in ESCENARIOS:
    for controlador in CONTROLADORES:
        for semilla in SEMILLAS:
            fila, sim = correr(clave, controlador, semilla)
            filas.append(fila)
            if semilla == SEMILLAS[0]:
                simulaciones[(clave, controlador)] = sim      # se guarda una corrida para las gráficas de detalle
        print(f"  {ESCENARIOS[clave]['nombre']:<26} {controlador:<11} listo")
resultados = pd.DataFrame(filas)
assert (resultados["colisiones"] == 0).all()
print(f"{len(resultados)} corridas en {time.time() - inicio:.0f} s, sin colisiones.")

# ---- cell 37
# @title
# ===== 10. Tabla comparativa =====
METRICAS = {
    "completaron": "Vehículos que completaron",
    "espera_media_s": "Espera promedio (s)",
    "viaje_medio_s": "Viaje promedio (s)",
    "fila_media": "Fila media por carril (veh)",
    "volumen_vph": "Volumen observado (veh/h)",
    "ocupacion_media_%": "Ocupación media (%)",
    "en_fila_externa": "En fila de entrada al final",
    "cambios_fase": "Cambios de fase",
}

def tabla_comparativa(df):
    renglones = []
    for clave, e in ESCENARIOS.items():
        for m, nombre in METRICAS.items():
            serie = lambda c: df[(df.escenario == clave) & (df.controlador == c)][m]
            f = serie("Fijo")
            renglon = {"Escenario": e["nombre"], "Métrica": nombre}
            for c in CONTROLADORES:
                renglon[c] = f"{serie(c).mean():,.1f} ± {serie(c).std():,.1f}"
            for c in CONTROLADORES:
                if c != "Fijo":   # sin base para un porcentaje si el fijo es ~0
                    renglon[f"Cambio {c}"] = f"{(serie(c).mean() - f.mean()) / f.mean() * 100:+.1f} %" if f.mean() > 0.5 else "—"
            renglones.append(renglon)
    return pd.DataFrame(renglones).set_index(["Escenario", "Métrica"])

tabla = tabla_comparativa(resultados)
display(tabla)

# ---- cell 38
# @title
# ===== 11. Gráfica: comparación de los tres escenarios =====
# Paleta validada para daltonismo (tres series): azul = fijo, naranja = heurística, verde agua = Q-Learning
COLOR_CTRL = {"Fijo": "#2a78d6", "Heurística": "#eb6834", "Q-Learning": "#00a080"}
TINTA, TINTA_2, MUTED, REJILLA, BASE, SUPERFICIE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

def estilo(ax, titulo=None):
    ax.set_facecolor(SUPERFICIE)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    ax.grid(axis="y", color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    if titulo:
        ax.set_title(titulo, fontsize=10.5, color=TINTA, loc="left", pad=8)

def barras_por_escenario(ax, df, metrica, titulo, fmt="{:.0f}"):
    claves = list(ESCENARIOS)
    x = np.arange(len(claves)); n = len(CONTROLADORES); ancho = 0.8 / n
    for k, ctrl in enumerate(CONTROLADORES):
        sub = df[df.controlador == ctrl].groupby("escenario")[metrica]
        medias = [sub.mean()[c] for c in claves]; desv = [sub.std()[c] for c in claves]
        pos = x + (k - (n - 1) / 2) * (ancho + 0.02)
        barras = ax.bar(pos, medias, ancho, yerr=desv, color=COLOR_CTRL[ctrl], label=ctrl,
                        error_kw={"ecolor": TINTA_2, "elinewidth": 1, "capsize": 3})
        for b, m, s in zip(barras, medias, desv):
            ax.annotate(fmt.format(m), (b.get_x() + b.get_width() / 2, m + s), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7.5, color=TINTA_2)
    ax.set_xticks(x, [ESCENARIOS[c]["nombre"].replace(". ", ".\n", 1) for c in claves])
    estilo(ax, titulo)

fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), facecolor=SUPERFICIE)
barras_por_escenario(axes[0, 0], resultados, "espera_media_s", "Espera promedio por vehículo (s)")
barras_por_escenario(axes[0, 1], resultados, "completaron", "Vehículos que completaron su recorrido")
barras_por_escenario(axes[1, 0], resultados, "fila_media", "Fila media por carril (vehículos)", fmt="{:.1f}")
barras_por_escenario(axes[1, 1], resultados, "cambios_fase", "Cambios de fase (3 intersecciones)")
handles = [Patch(fc=COLOR_CTRL[c], label=c) for c in CONTROLADORES]
fig.legend(handles=handles, loc="upper left", ncol=len(CONTROLADORES), frameon=False, fontsize=9.5, bbox_to_anchor=(0.01, 0.965))
fig.suptitle("Tiempos fijos vs. heurística vs. Q-Learning — promedio de 5 semillas (barras de error = desviación estándar)",
             x=0.02, ha="left", fontsize=12, color=TINTA, y=0.99)
plt.tight_layout(rect=(0, 0, 1, 0.93)); plt.close("all")

# ---- cell 39
# @title
# ===== 12. Gráfica: detalle del escenario seleccionado (ESCENARIO) =====
def media_movil(x, w=60):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(w) / w, mode="valid")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=SUPERFICIE, gridspec_kw={"width_ratios": [1.25, 1]})
for ctrl in CONTROLADORES:
    sim = simulaciones[(ESCENARIO, ctrl)]
    fila = media_movil([x["fila_total"] for x in sim.serie])
    t = np.arange(len(fila)) + 60
    ax1.plot(t / 60, fila, color=COLOR_CTRL[ctrl], linewidth=2, label=ctrl)
    ax1.annotate(ctrl, (t[-1] / 60, fila[-1]), xytext=(4, 0), textcoords="offset points",
                 va="center", fontsize=8.5, color=TINTA_2)
ax1.axvspan(0, CALENTAMIENTO / 60, color=REJILLA, alpha=0.6, lw=0)
ax1.text(CALENTAMIENTO / 120, ax1.get_ylim()[1] * 0.95, "calentamiento", ha="center", va="top", fontsize=8, color=MUTED)
ax1.set_xlabel("minuto de simulación", fontsize=8.5, color=MUTED)
estilo(ax1, f"Vehículos en fila en los 12 accesos (media móvil de 60 s), semilla {SEMILLAS[0]}")

# Espera promedio por entrada externa (misma corrida)
entradas = sorted(DEMANDA_BASE_VPH)
x = np.arange(len(entradas)); n = len(CONTROLADORES); ancho = 0.8 / n
for k, ctrl in enumerate(CONTROLADORES):
    esperas = []
    sim = simulaciones[(ESCENARIO, ctrl)]
    for e in entradas:
        vs = [v.tiempo_espera_total() for v in sim.terminados if v.origen == e and v.t_llegada >= CALENTAMIENTO]
        esperas.append(np.mean(vs) if vs else 0)
    ax2.bar(x + (k - (n - 1) / 2) * (ancho + 0.02), esperas, ancho, color=COLOR_CTRL[ctrl], label=ctrl)
ax2.set_xticks(x, [f"{i}\n{a}" for i, a in entradas])
estilo(ax2, f"Espera promedio por entrada (s), semilla {SEMILLAS[0]}")
ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.suptitle(f"Detalle — {ESCENARIOS[ESCENARIO]['nombre']}", x=0.01, ha="left", fontsize=12, color=TINTA)
plt.tight_layout(); plt.close("all")

# ---- cell 40
# @title
# ===== 13. Gráfica: ¿cómo reparten el verde la heurística y Q-Learning en el escenario desbalanceado? =====
des = resultados[resultados.escenario == "desbalanceada"]
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2), facecolor=SUPERFICIE)
paneles = [
    (ax1, ("volumen_EO_vph", "volumen_NS_vph"), "Volumen medido por los detectores (veh/h)", "{:,.0f}"),
    (ax2, ("verde_medio_EO_s", "verde_medio_NS_s"), "Duración media de cada verde (s)", "{:.0f}"),
    (ax3, ("espera_eje_s", "espera_transversal_s"), "Espera promedio por vehículo (s)", "{:.0f}"),
]
etiquetas = [["Grupos\nEste–Oeste", "Grupos\nNorte–Sur"]] * 2 + [["Entradas del\neje García Roel", "Entradas\ntransversales"]]
for (ax, (m1, m2), titulo, fmt), etq in zip(paneles, etiquetas):
    x = np.arange(2); n = len(CONTROLADORES); ancho = 0.8 / n
    for k, ctrl in enumerate(CONTROLADORES):
        sub = des[des.controlador == ctrl]
        medias = [sub[m1].mean(), sub[m2].mean()]; desv = [sub[m1].std(), sub[m2].std()]
        barras = ax.bar(x + (k - (n - 1) / 2) * (ancho + 0.02), medias, ancho, yerr=desv, color=COLOR_CTRL[ctrl],
                        error_kw={"ecolor": TINTA_2, "elinewidth": 1, "capsize": 3})
        for b, m, s in zip(barras, medias, desv):
            ax.annotate(fmt.format(m), (b.get_x() + b.get_width() / 2, m + s), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7.5, color=TINTA_2)
    ax.set_xticks(x, etq)
    estilo(ax, titulo)
fig.legend(handles=[Patch(fc=COLOR_CTRL[c], label=c) for c in CONTROLADORES], loc="upper right", ncol=len(CONTROLADORES),
           frameon=False, fontsize=9.5, bbox_to_anchor=(0.99, 1.0))
fig.suptitle("C. Demanda desbalanceada — promedio de 5 semillas", x=0.01, ha="left", fontsize=12, color=TINTA)
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.close("all")

# ---- export para la presentación
import pickle
net = {"celdas": {cid: (c.x, c.y, c.tipo, c.inter, c.acceso, c.linea_alto, c.grupo) for cid, c in RED.celdas.items()},
       "centros": {i: tuple(I.centro) for i, I in RED.inter.items()},
       "u": {i: {a: tuple(v) for a, v in I.u.items()} for i, I in RED.inter.items()}}
snap = {}
for ctrl in ["Fijo", "Heurística"]:
    s = SimulacionCorredor(demanda_vph=demanda_escenario("media"), semilla=SEMILLAS[0],
                           crear_controladores=CONTROLADORES[ctrl]).ejecutar(900)
    snap[ctrl] = s.historial[299:900]
pickle.dump({"net": net, "resultados": resultados, "curva": CURVA_Q, "snap": snap,
             "serie": {k: [x["fila_total"] for x in v.serie] for k, v in simulaciones.items()}},
            open("export.pkl", "wb"))
print("EXPORT OK")
