import json
import math
import numpy as np
from red import RED, ESCALA, ENLACES


def calcular_orientaciones(red):
    """Devuelve {cid: angulo_grados} para que vehículos y semáforos apunten en el sentido del carril."""
    angulos = {}
    for nombre, I in red.inter.items():
        for a, cids in I.entrada.items():
            dx, dy = -I.u[a]
            ang = math.degrees(math.atan2(dy, dx))
            for cid in cids:
                angulos[cid] = ang
        for a, cids in I.salida.items():
            dx, dy = I.u[a]
            ang = math.degrees(math.atan2(dy, dx))
            for cid in cids:
                angulos[cid] = ang
        for k, cid in enumerate(I.cajon):
            c_act = red.celdas[cid]
            c_sig = red.celdas[I.cajon[(k + 1) % 4]]
            angulos[cid] = math.degrees(math.atan2(c_sig.y - c_act.y, c_sig.x - c_act.x))

    for (ia, sa), ids in red.enlace.items():
        ib, eb = ENLACES[(ia, sa)]
        destino_final = red.celdas[red.inter[ib].entrada[eb][0]]
        for idx, cid in enumerate(ids):
            c_act = red.celdas[cid]
            c_sig = red.celdas[ids[idx + 1]] if idx + 1 < len(ids) else destino_final
            angulos[cid] = math.degrees(math.atan2(c_sig.y - c_act.y, c_sig.x - c_act.x))

    return angulos


def exportar_mapa(ruta_salida="mapa_corredor.json"):
    angulos = calcular_orientaciones(RED)
    datos = {
        "escala_px_por_celda": round(1.0 / ESCALA, 4),
        "intersecciones": {
            nombre: {
                "x": round(float(I.centro[0]), 4),
                "y": round(float(I.centro[1]), 4),
                "grupos": I.grupo_de_acceso,
            }
            for nombre, I in RED.inter.items()
        },
        "celdas": [
            {
                "id": c.id,
                "x": round(c.x, 4),
                "y": round(c.y, 4),
                "angulo": round(angulos.get(c.id, 0.0), 2),
                "tipo": c.tipo,
                "inter": c.inter,
                "acceso": c.acceso,
                "linea_alto": c.linea_alto,
                "grupo": c.grupo,
            }
            for c in RED.celdas.values()
        ],
        "semaforos": [
            {
                "id": cid,
                "inter": RED.celdas[cid].inter,
                "acceso": RED.celdas[cid].acceso,
                "grupo": RED.celdas[cid].grupo,
                "x": round(RED.celdas[cid].x, 4),
                "y": round(RED.celdas[cid].y, 4),
                "angulo": round(angulos.get(cid, 0.0), 2),
            }
            for cid in RED.lineas_alto
        ],
    }

    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)
    print(f"Mapa exportado en '{ruta_salida}' ({len(datos['celdas'])} celdas, {len(datos['semaforos'])} semáforos).")


if __name__ == "__main__":
    exportar_mapa()

