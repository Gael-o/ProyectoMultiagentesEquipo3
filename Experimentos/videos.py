# Videos: fijo, heurística y Q-Learning lado a lado, misma semilla (11), un video por escenario.
import pickle, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont

snap = pickle.load(open("./snap.pkl", "rb"))
net = pickle.load(open("reporte_exp.pkl", "rb"))["net"]
celdas, T = net["celdas"], net["tipos"]
W, H = 1920, 680
PW, PH, TOP = 606, 430, 130
import glob
_f = sorted(glob.glob("/usr/share/fonts/**/Inter-Regular.*", recursive=True)) + sorted(glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True))
_b = sorted(glob.glob("/usr/share/fonts/**/Inter-SemiBold.*", recursive=True)) + sorted(glob.glob("/usr/share/fonts/**/DejaVuSans-Bold.ttf", recursive=True))
REG, BOLD = _f[0], _b[0]
f_t, f_h, f_s = ImageFont.truetype(BOLD, 34), ImageFont.truetype(BOLD, 30), ImageFont.truetype(REG, 23)
INK, MUTED = (31, 42, 48), (107, 119, 128)
CC = {"Fijo": (120, 128, 135), "Heurística": (7, 113, 132), "Q-Learning": (201, 143, 0)}
COL = {T["ENTRADA"]: (205, 220, 235), T["SALIDA"]: (243, 222, 205), T["CAJON"]: (120, 130, 138), T["ENLACE"]: (214, 222, 196)}
LUZ = {"verde": (47, 158, 68), "amarillo": (245, 159, 0), "rojo": (224, 49, 49)}
xs = np.array([c[0] for c in celdas.values()]); ys = np.array([c[1] for c in celdas.values()])
x0, x1, y0, y1 = xs.min() - 2, xs.max() + 2, ys.min() - 2, ys.max() + 2
s = min(PW / (x1 - x0), (PH - 60) / (y1 - y0))


def P(x, y, k):
    ox = 20 + k * (PW + 20) + (PW - (x1 - x0) * s) / 2
    return ox + (x - x0) * s, TOP + 40 + (y1 - y) * s


ESC = {"baja": "A. Demanda baja (20 %)", "media": "B. Demanda media (40 %)",
       "desbalanceada": "C. Demanda desbalanceada (eje 70 %, transversales 15 %)", "alta": "D. Demanda alta (50 %)"}
CTRLS = ["Fijo", "Heurística", "Q-Learning"]
base = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(base)
for k, ctrl in enumerate(CTRLS):
    for cid, c in celdas.items():
        px, py = P(c[0], c[1], k); r = s * 0.42
        d.rectangle([px - r, py - r, px + r, py + r], fill=COL[c[2]])
    d.text((20 + k * (PW + 20) + PW / 2, TOP + 8), ctrl, font=f_h, fill=CC[ctrl], anchor="mm")

for esc, titulo in ESC.items():
    out = f"./video/Simulacion_{esc}.mp4"
    import os; os.makedirs("./video", exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for t in range(300, 1801):
        im = base.copy(); dr = ImageDraw.Draw(im)
        mm, ss = divmod(t, 60)
        dr.text((20, 22), titulo, font=f_t, fill=INK)
        dr.text((20, 72), f"Misma semilla (11) y mismas llegadas para los tres controladores · minuto {mm:02d}:{ss:02d} de la simulación",
                font=f_s, fill=MUTED)
        for k, ctrl in enumerate(CTRLS):
            h = snap[(esc, ctrl)][t - 1]
            nf = 0
            for x, y, e in h["veh"]:
                px, py = P(x, y, k); r = s * 0.5
                q = e in ("detenido", "esperando"); nf += q
                dr.rectangle([px - r, py - r, px + r, py + r], fill=(217, 72, 15) if q else (62, 76, 85))
            for cid, (inter, g) in net["semaforos"].items():
                px, py = P(celdas[cid][0], celdas[cid][1], k); r = s * 0.75
                dr.ellipse([px - r, py - r, px + r, py + r], outline=LUZ[h["luces"][(inter, g)]], width=3)
            cx = 20 + k * (PW + 20)
            dr.text((cx + PW / 2, TOP + PH + 30), f"en fila {nf}  ·  sin poder entrar {h['externa']}  ·  completaron {h['terminados']}",
                    font=f_s, fill=INK, anchor='mm')
        ff.stdin.write(im.tobytes())
    ff.stdin.close(); ff.wait()
    print("video", esc, "ok")
