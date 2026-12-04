"""Reproduce los experimentos del reporte con el código modular de esta carpeta.

Uso (desde la carpeta Python/):
    python experimentos.py                  # 4 escenarios x 3 controladores x 5 semillas (60 corridas)
    python experimentos.py --rapido         # solo Fijo y Heurística (no entrena Q-Learning)
    python experimentos.py --salida ../Datos

Escribe en la carpeta de salida:
    resultados_corridas.csv   una fila por corrida (escenario, controlador, semilla y todas las métricas)
    resultados_resumen.csv    promedio y desviación estándar por escenario y controlador, con la mejora vs. el fijo
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from controladores import (
    crear_controladores_fijos,
    crear_controladores_heuristicos,
    crear_controladores_q,
    entrenar_q,
)
from simulacion import (
    CALENTAMIENTO,
    ESCENARIOS,
    PASOS_EXPERIMENTO,
    SEMILLAS,
    SimulacionCorredor,
    demanda_escenario,
)


def correr(escenario, controlador, semilla, fabrica):
    sim = SimulacionCorredor(
        demanda_vph=demanda_escenario(escenario),
        semilla=semilla,
        crear_controladores=fabrica,
        registrar_historial=False,
    )
    sim.ejecutar(PASOS_EXPERIMENTO)
    fila = {"escenario": escenario, "controlador": controlador, "semilla": semilla}
    fila.update(sim.resumen(desde=CALENTAMIENTO))
    return fila


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="../Datos", help="carpeta donde se escriben los CSV")
    ap.add_argument("--rapido", action="store_true", help="omite Q-Learning (no entrena)")
    args = ap.parse_args()
    os.makedirs(args.salida, exist_ok=True)

    fabricas = {"Fijo": crear_controladores_fijos, "Heurística": crear_controladores_heuristicos}
    if not args.rapido:
        t0 = time.time()
        print("Entrenando Q-Learning (30 episodios, semillas 1000 a 1029)...")
        tablas, _ = entrenar_q(guiada=True, usar_H=True)
        print(f"  listo en {time.time() - t0:.0f} s")
        fabricas["Q-Learning"] = lambda red: crear_controladores_q(tablas, entrenar=False, epsilon=0.0)(red)

    filas = []
    for esc in ESCENARIOS:
        for nombre, fab in fabricas.items():
            for semilla in SEMILLAS:
                filas.append(correr(esc, nombre, semilla, fab))
            print(f"  {ESCENARIOS[esc]['nombre']:<26} {nombre:<11} listo")
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(args.salida, "resultados_corridas.csv"), index=False)

    g = df.groupby(["escenario", "controlador"])["espera_media_s"].agg(["mean", "std"]).reset_index()
    fijo = g[g.controlador == "Fijo"].set_index("escenario")["mean"]
    g["mejora_vs_fijo_%"] = [0.0 if c == "Fijo" else 100 * (fijo[e] - m) / fijo[e]
                             for e, c, m in zip(g.escenario, g.controlador, g["mean"])]
    g = g.rename(columns={"mean": "espera_media_s", "std": "desv_est_s"}).round(2)
    g.to_csv(os.path.join(args.salida, "resultados_resumen.csv"), index=False)
    print(g.to_string(index=False))


if __name__ == "__main__":
    main()
