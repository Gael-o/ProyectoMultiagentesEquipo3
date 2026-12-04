from collections import deque
import numpy as np
from red import CAJON, ENLACES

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