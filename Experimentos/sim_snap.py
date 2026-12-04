# Corre las 3 simulaciones (fijo, heurística, Q-Learning) en los 4 escenarios con la misma semilla (11)
# y guarda, paso a paso, vehículos, luces, fila externa y completados (para la figura y los videos).
import os, sys, pickle
os.environ.setdefault("MPLBACKEND", "Agg")
src = open("corredor.py", encoding="utf-8").read()
src = src[:src.index("# ---- cell 35")]          # definiciones + pruebas + entrenamiento de Q (sin los experimentos)
exec(src)
ESC4 = {"baja": (0.20, 0.20), "media": (0.40, 0.40), "desbalanceada": (0.70, 0.15), "alta": (0.50, 0.50)}
def demanda_factor(fe, ft):
    return {k: v * (fe if k in EJE_GARCIA_ROEL else ft) for k, v in DEMANDA_BASE_VPH.items()}
PASOS = 1800
out = {}
for esc, (fe, ft) in ESC4.items():
    for ctrl in ["Fijo", "Heurística", "Q-Learning"]:
        sim = SimulacionCorredor(demanda_vph=demanda_factor(fe, ft), semilla=11, crear_controladores=CONTROLADORES[ctrl])
        pasos = []
        for _ in range(PASOS):
            sim.step()
            h = sim.historial[-1]
            pasos.append({"t": h["t"], "veh": h["veh"], "luces": h["luces"], "terminados": h["terminados"],
                          "externa": sum(len(c) for c in sim.cola_externa.values())})
            sim.historial = []
        out[(esc, ctrl)] = pasos
        print(esc, ctrl, "externa final", pasos[-1]["externa"], "terminados", pasos[-1]["terminados"])
pickle.dump(out, open("./snap.pkl", "wb"))
print("SNAP OK")