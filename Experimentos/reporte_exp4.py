# Experimentos complementarios para el reporte (se corren DESPUÉS de todo el notebook):
# 1) Barrido de demanda (20 % a 60 %) con los 3 controladores y las 5 semillas de evaluación.
# 2) Bloqueos entre intersecciones: % del tiempo con el acceso que recibe tráfico del vecino lleno (fila >= 8 de 10).
# 3) Robustez: Q-Learning entrenado con otras semillas de entrenamiento (1100 y 1200).
# 4) Ablación: Q-Learning sin la variable "vecino lleno" (umbral imposible) para ver su efecto en demanda alta.
import os, sys, time, pickle
os.environ.setdefault("MPLBACKEND", "Agg")
NB = sys.argv[1] if len(sys.argv) > 1 else "corredor.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "reporte_exp4.pkl"
exec(open(NB, encoding="utf-8").read())

DET_ENLACE = {"D-I02-SO", "D-I02-NE", "D-I01-GR", "D-I06-SO"}   # accesos que reciben el tráfico del cruce vecino


def correr_con(demanda, crear, semilla):
    sim = SimulacionCorredor(demanda_vph=demanda, semilla=semilla, registrar_historial=False,
                             crear_controladores=crear).ejecutar(PASOS_EXPERIMENTO)
    fila = sim.resumen(desde=CALENTAMIENTO)
    ds = [d for d in sim.detectores if d.id in DET_ENLACE]
    fila["bloqueo_%"] = 100 * float(np.mean([np.mean(np.array(d.serie_fila[CALENTAMIENTO:]) >= UMBRAL_SPILLBACK) for d in ds]))
    return fila


def demanda_factor(f_eje, f_trans):
    return {k: v * (f_eje if k in EJE_GARCIA_ROEL else f_trans) for k, v in DEMANDA_BASE_VPH.items()}


ESC4 = {"baja": (0.20, 0.20), "media": (0.40, 0.40), "desbalanceada": (0.70, 0.15), "alta": (0.50, 0.50)}

# ---------- 1-2) Barrido de demanda + bloqueos ----------
inicio = time.time()
barrido = []
for f in [0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60]:
    for ctrl in ["Fijo", "Heurística", "Q-Learning"]:
        for semilla in SEMILLAS:
            barrido.append({"factor": f, "controlador": ctrl, "semilla": semilla,
                            **correr_con(demanda_factor(f, f), CONTROLADORES[ctrl], semilla)})
barrido = pd.DataFrame(barrido)
print(f"Barrido: {len(barrido)} corridas en {time.time() - inicio:.0f} s")
print(barrido.groupby(["factor", "controlador"])[["espera_media_s", "en_fila_externa", "bloqueo_%", "cambios_fase"]].mean().round(1))

bloqueos = []
for clave, (fe, ft) in ESC4.items():
    for ctrl in ["Fijo", "Heurística", "Q-Learning"]:
        for semilla in SEMILLAS:
            bloqueos.append({"escenario": clave, "controlador": ctrl, "semilla": semilla,
                             **correr_con(demanda_factor(fe, ft), CONTROLADORES[ctrl], semilla)})
bloqueos = pd.DataFrame(bloqueos)
print(bloqueos.groupby(["escenario", "controlador"])[["espera_media_s", "bloqueo_%"]].mean().round(1))


pickle.dump({"barrido": barrido, "bloqueos": bloqueos}, open(OUT, "wb"))
print("REPORTE_EXP4 OK")
