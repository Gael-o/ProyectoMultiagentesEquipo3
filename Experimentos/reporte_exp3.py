# Experimentos complementarios para el reporte (se corren DESPUÉS de todo el notebook):
# 1) Barrido de demanda (20 % a 60 %) con los 3 controladores y las 5 semillas de evaluación.
# 2) Bloqueos entre intersecciones: % del tiempo con el acceso que recibe tráfico del vecino lleno (fila >= 8 de 10).
# 3) Robustez: Q-Learning entrenado con otras semillas de entrenamiento (1100 y 1200).
# 4) Ablación: Q-Learning sin la variable "vecino lleno" (umbral imposible) para ver su efecto en demanda alta.
import os, sys, time, pickle
os.environ.setdefault("MPLBACKEND", "Agg")
NB = sys.argv[1] if len(sys.argv) > 1 else "corredor.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "reporte_exp3.pkl"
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

# ---------- 3-4) Robustez y ablación del vecino ----------
def evaluar_tablas(tablas, etiqueta):
    filas = []
    for clave, (fe, ft) in ESC4.items():
        for semilla in SEMILLAS:
            filas.append({"variante": etiqueta, "escenario": clave, "semilla": semilla,
                          **correr_con(demanda_factor(fe, ft), crear_controladores_q(tablas, guiada=True, usar_H=True), semilla)})
    return filas


variantes = evaluar_tablas(TABLAS_Q, "Q (semillas 1000-1029)")
for s0 in (1100, 1200):
    tablas, _ = entrenar_q(guiada=True, usar_H=True, semilla=s0)
    variantes += evaluar_tablas(tablas, f"Q (semillas {s0}-{s0 + 29})")
UMBRAL_ORIGINAL = UMBRAL_SPILLBACK
UMBRAL_SPILLBACK = LARGO_CARRIL + 1          # la variable "vecino lleno" nunca se activa
tablas_sv, _ = entrenar_q(guiada=True, usar_H=True, semilla=SEMILLA_ENTRENAMIENTO)
variantes += evaluar_tablas(tablas_sv, "Q sin variable vecino")
UMBRAL_SPILLBACK = UMBRAL_ORIGINAL
variantes = pd.DataFrame(variantes)
print(variantes.groupby(["variante", "escenario"])[["espera_media_s", "en_fila_externa", "bloqueo_%"]].mean().round(1))

pickle.dump({"variantes": variantes}, open(OUT, "wb"))
print("REPORTE_EXP3 OK")
