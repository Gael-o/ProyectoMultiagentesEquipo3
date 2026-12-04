from collections import deque
import numpy as np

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