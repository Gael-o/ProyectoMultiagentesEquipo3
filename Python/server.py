import json
import socket
from exportar_mapa import calcular_orientaciones
from simulacion import SimulacionCorredor, ESCENARIOS, demanda_escenario
from controladores import (
    crear_controladores_fijos,
    crear_controladores_heuristicos,
    crear_controladores_q,
    entrenar_q,
)

HOST = "127.0.0.1"
PORT = 5000


class ServidorCorredor:
    def __init__(self):
        self.escenario = "media"
        self.controlador = "Fijo"
        self.tablas_q = None
        self.sim = None
        self.angulos = {}
        self.reiniciar(self.escenario, self.controlador, semilla=42)

    def _fabrica_controladores(self, nombre):
        if nombre == "Heurística":
            return crear_controladores_heuristicos
        if nombre == "Q":
            if self.tablas_q is None:
                print("Entrenando agente Q-Learning (30 episodios)...")
                self.tablas_q, _ = entrenar_q(guiada=True, usar_H=True)
                print("Entrenamiento Q completado.")
            return crear_controladores_q(self.tablas_q, entrenar=False, epsilon=0.0)
        return crear_controladores_fijos

    def reiniciar(self, escenario="media", controlador="Fijo", semilla=42):
        self.escenario = escenario
        self.controlador = controlador
        demanda = demanda_escenario(escenario) if escenario in ESCENARIOS else None
        self.sim = SimulacionCorredor(
            demanda_vph=demanda,
            semilla=semilla,
            crear_controladores=self._fabrica_controladores(controlador),
            registrar_historial=False,
        )
        self.angulos = calcular_orientaciones(self.sim.red)

    def estado_json(self):
        vehiculos = []
        for cid, v in self.sim.mapa.items():
            c = self.sim.red.celdas[cid]
            vehiculos.append({
                "id": int(v.id),
                "x": round(c.x, 4),
                "y": round(c.y, 4),
                "angulo": round(self.angulos.get(cid, 0.0), 2),
                "celda": cid,
                "tipo": c.tipo,
            })

        semaforos = []
        for cid in self.sim.red.lineas_alto:
            c = self.sim.red.celdas[cid]
            luz = c.semaforo.luz(c.grupo) if c.semaforo else "rojo"
            semaforos.append({
                "id": cid,
                "inter": c.inter,
                "acceso": c.acceso,
                "grupo": c.grupo,
                "luz": luz,
            })

        return {
            "t": self.sim.t,
            "escenario": self.escenario,
            "controlador": self.controlador,
            "vehiculos": vehiculos,
            "semaforos": semaforos,
            "metricas": {
                "activos": len(self.sim.activos),
                "terminados": len(self.sim.terminados),
                "colisiones": self.sim.colisiones,
            },
        }

    def procesar_comando(self, msg):
        cmd = msg.get("cmd", "STEP").upper()
        if cmd == "PING":
            return {"ok": True, "msg": "pong"}
        if cmd == "RESET":
            self.reiniciar(
                escenario=msg.get("escenario", self.escenario),
                controlador=msg.get("controlador", self.controlador),
                semilla=int(msg.get("semilla", 42)),
            )
            return self.estado_json()
        if cmd == "STEP":
            pasos = int(msg.get("pasos", 1))
            self.sim.ejecutar(pasos)
            return self.estado_json()
        if cmd == "STATE":
            return self.estado_json()
        return {"ok": False, "error": f"Comando desconocido: {cmd}"}


def iniciar_servidor():
    srv = ServidorCorredor()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen(1)
        print(f"Servidor TCP escuchando en {HOST}:{PORT} (esperando a Unity)...")

        while True:
            conn, addr = s.accept()
            print(f"Cliente conectado desde {addr}")
            with conn:
                buffer = ""
                while True:
                    data = conn.recv(4096)
                    if not data:
                        print("Cliente desconectado.")
                        break
                    buffer += data.decode("utf-8")
                    while "\n" in buffer:
                        linea, buffer = buffer.split("\n", 1)
                        linea = linea.strip()
                        if not linea:
                            continue
                        try:
                            req = json.loads(linea)
                            resp = srv.procesar_comando(req)
                        except Exception as e:
                            resp = {"ok": False, "error": str(e)}
                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))


if __name__ == "__main__":
    iniciar_servidor()