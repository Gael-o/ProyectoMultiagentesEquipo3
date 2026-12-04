# Experimentos adicionales para el reporte final (se corren DESPUÉS de todo el notebook).
# 1) Escenario de demanda alta (50 % de la demanda real) con los 3 controladores y las 5 semillas de evaluación.
# 2) Diagnóstico de Q-Learning: visitas por estado, origen de cada decisión y coincidencia con la heurística.
# 3) Recompensa de la heurística medida con la misma función de recompensa que Q-Learning.
# 4) Historial de las 3 simulaciones (fijo, heurística, Q-Learning) en cada escenario, misma semilla, para figuras y videos.
import os, sys, time, pickle
os.environ.setdefault("MPLBACKEND", "Agg")
NB = sys.argv[1] if len(sys.argv) > 1 else "corredor.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "reporte_exp.pkl"
exec(open(NB, encoding="utf-8").read())          # todo el notebook: red, agentes, entrenamiento y experimentos

# ---------- 1) Demanda alta ----------
ESCENARIOS["alta"] = {"nombre": "D. Demanda alta", "eje": 0.50, "transversal": 0.50}
inicio = time.time()
filas_alta = []
for controlador in CONTROLADORES:
    for semilla in SEMILLAS:
        fila, sim = correr("alta", controlador, semilla)
        filas_alta.append(fila)
alta = pd.DataFrame(filas_alta)
assert (alta["colisiones"] == 0).all()
print(f"Demanda alta: {len(alta)} corridas en {time.time() - inicio:.0f} s")
print(alta.groupby("controlador")[["espera_media_s", "viaje_medio_s", "completaron", "en_fila_externa", "cambios_fase"]].mean().round(1))


# ---------- 2) Diagnóstico de Q-Learning ----------
class ControladorQDiag(ControladorQ):
    """Mismo agente (no cambia ninguna decisión); solo registra qué habría hecho la heurística en cada punto de decisión."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.registro = []      # (motivo, accion_q, accion_heuristica, visitas_min_del_estado)

    def terminar_verde(self, sim):
        antes = self.acciones.copy()
        actual = self.grupo_fase
        otro = next(g for g in self.grupos if g != actual)
        H_verde, H_rojo = self.H(actual), self.H(otro)
        s = self.estado(sim) if self.t_fase >= self.g_min else None
        res = super().terminar_verde(sim)
        nuevo = self.acciones - antes
        if nuevo:
            motivo = next(iter(nuevo))
            heur = self._accion_heuristica(H_verde, H_rojo) == CAMBIAR or (H_rojo > 0 and self.t_fase >= self.g_max)
            self.registro.append((motivo, bool(res), bool(heur), min(self.tabla.visitas(s))))
        return res


def crear_q_diag(tablas):
    def crear(red):
        ctrls = []
        for nombre, I in red.inter.items():
            q = ControladorQDiag(nombre, list(TIEMPOS_VERDE[nombre]), TIEMPOS_VERDE[nombre], tabla=tablas[nombre],
                                 entrenar=False, epsilon=0.0, guiada=True, usar_H=True)
            for cids in I.entrada.values():
                red.celdas[cids[-1]].semaforo = q
            ctrls.append(q)
        return ctrls
    return crear


class HeuristicoConRecompensa(ControladorHeuristico):
    """La heurística, sin cambios, midiendo la MISMA recompensa que Q-Learning (para compararlas)."""
    recompensa_paso = ControladorQ.recompensa_paso

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.recompensa_total = 0.0

    def step(self, sim):
        fase_antes = self.i_fase
        super().step(sim)
        r = self.recompensa_paso()
        if self.i_fase != fase_antes and self.fase == AMARILLO:
            r -= LAMBDA_CAMBIO
        self.recompensa_total += r


def crear_heur_r(red):
    return crear_controladores_fijos(red, clase=HeuristicoConRecompensa)


registros, recompensas, esperas_diag = [], [], []
for clave in ["baja", "media", "desbalanceada", "alta"]:
    for semilla in SEMILLAS:
        sq = SimulacionCorredor(demanda_vph=demanda_escenario(clave), semilla=semilla, registrar_historial=False,
                                crear_controladores=crear_q_diag(TABLAS_Q)).ejecutar(PASOS_EXPERIMENTO)
        esperas_diag.append((clave, semilla, sq.resumen(desde=CALENTAMIENTO)["espera_media_s"]))
        for c in sq.controladores:
            for (motivo, aq, ah, nmin) in c.registro:
                registros.append({"escenario": clave, "semilla": semilla, "inter": c.inter, "motivo": motivo,
                                  "q_cambia": aq, "heur_cambia": ah, "visitas_min": nmin})
        sh = SimulacionCorredor(demanda_vph=demanda_escenario(clave), semilla=semilla, registrar_historial=False,
                                crear_controladores=crear_heur_r).ejecutar(PASOS_EXPERIMENTO)
        recompensas.append({"escenario": clave, "semilla": semilla,
                            "Q-Learning": sum(c.recompensa_total for c in sq.controladores) / PASOS_EXPERIMENTO,
                            "Heurística": sum(c.recompensa_total for c in sh.controladores) / PASOS_EXPERIMENTO})
diag = pd.DataFrame(registros)
recomp = pd.DataFrame(recompensas)

# las corridas de diagnóstico deben dar exactamente la misma espera que la evaluación normal de Q-Learning
todos = pd.concat([resultados, alta])
for clave, semilla, esp in esperas_diag:
    ref = todos[(todos.escenario == clave) & (todos.controlador == "Q-Learning") & (todos.semilla == semilla)].espera_media_s.iloc[0]
    assert abs(ref - esp) < 1e-9, (clave, semilla, ref, esp)
print("Diagnóstico: mismas esperas que la evaluación de Q-Learning ✔")
print(recomp.groupby("escenario")[["Heurística", "Q-Learning"]].mean().round(3))

visitas = {i: pd.DataFrame([{"estado": s, "n_mantener": n[0], "n_cambiar": n[1]} for s, n in t.n.items()])
           for i, t in TABLAS_Q.items()}

# ---------- 4) Historial para figuras y video: mismo escenario, misma semilla, mismos minutos ----------
historial = {}
for clave in ["baja", "media", "desbalanceada", "alta"]:
    for ctrl in CONTROLADORES:
        s = SimulacionCorredor(demanda_vph=demanda_escenario(clave), semilla=SEMILLAS[0],
                               crear_controladores=CONTROLADORES[ctrl]).ejecutar(1200)
        historial[(clave, ctrl)] = {"h": s.historial, "serie": s.serie}

net = {"celdas": {cid: (c.x, c.y, c.tipo, c.inter, c.acceso, c.linea_alto, c.grupo) for cid, c in RED.celdas.items()},
       "centros": {i: tuple(I.centro) for i, I in RED.inter.items()},
       "u": {i: {a: tuple(v) for a, v in I.u.items()} for i, I in RED.inter.items()},
       "semaforos": {cid: (RED.celdas[cid].inter, RED.celdas[cid].grupo) for cid in RED.lineas_alto},
       "tipos": {"ENTRADA": ENTRADA, "SALIDA": SALIDA, "CAJON": CAJON, "ENLACE": ENLACE}}
curva = CURVA_Q.copy()
pickle.dump({"resultados": resultados, "alta": alta, "diag": diag, "recompensa": recomp, "visitas": visitas,
             "curva": curva, "historial": historial, "net": net,
             "constantes": {"VERDE": VERDE, "AMARILLO": AMARILLO, "ROJO": ROJO, "TODO_ROJO": TODO_ROJO}},
            open(OUT, "wb"))
print("REPORTE_EXP OK")