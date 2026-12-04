import json
import socket

HOST = "127.0.0.1"
PORT = 5000


def enviar(sock, archivo, payload):
    sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
    linea = archivo.readline()
    return json.loads(linea)


def probar_servidor():
    with socket.create_connection((HOST, PORT), timeout=10) as sock:
        archivo = sock.makefile("r", encoding="utf-8")

        print("1) PING:", enviar(sock, archivo, {"cmd": "PING"}))

        estado = enviar(sock, archivo, {
            "cmd": "RESET",
            "escenario": "media",
            "controlador": "Heurística",
            "semilla": 42,
        })
        print(f"2) RESET -> t={estado['t']}, semaforos={len(estado['semaforos'])}")

        for _ in range(10):
            estado = enviar(sock, archivo, {"cmd": "STEP"})
            luces_i01 = {s["acceso"]: s["luz"] for s in estado["semaforos"] if s["inter"] == "I01"}
            print(f"   t={estado['t']:>2}s | activos={estado['metricas']['activos']:>2} | I01={luces_i01}")


if __name__ == "__main__":
    probar_servidor()

