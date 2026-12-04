from collections import deque, Counter
import numpy as np
import pandas as pd
from red import SEMILLA, RedCorredor, DEMANDA_BASE_VPH, ENTRADA, SALIDA, CAJON, ENLACE
from agentes import AgenteVehiculo, crear_detectores
from controladores import (
    crear_controladores_fijos,
    prioridad_grupo,
    TablaQ,
    crear_controladores_q,
    crear_controladores_heuristicos,
)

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
    
    # @title
# ===== 8. Escenarios de demanda =====
# Selector: escenario que se muestra en el detalle (y después en la animación)
ESCENARIO = "media"          # "baja" | "media" | "desbalanceada" | "alta"

SEMILLAS = [11, 22, 33, 44, 55]    # las mismas para todos los controladores
PASOS_EXPERIMENTO = 3600           # 1 hora simulada
CALENTAMIENTO = 300                # segundos iniciales que no se miden

EJE_GARCIA_ROEL = {("I01", "DE"), ("I06", "NE")}     # entradas externas del eje Este–Oeste del corredor

ESCENARIOS = {
    "baja":          {"nombre": "A. Demanda baja",          "eje": 0.20, "transversal": 0.20},
    "media":         {"nombre": "B. Demanda media",         "eje": 0.40, "transversal": 0.40},
    "desbalanceada": {"nombre": "C. Demanda desbalanceada", "eje": 0.70, "transversal": 0.15},
    "alta":          {"nombre": "D. Demanda alta",          "eje": 0.50, "transversal": 0.50},   # por encima de la saturación (~45 %)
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