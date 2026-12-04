# Figuras del reporte (a partir de los resultados de reporte_exp*.py)
import pickle, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

OUT = "./fig/"
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Inter", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "savefig.dpi": 300,
                     "axes.edgecolor": "#9AA5AD", "axes.linewidth": 0.8})
INK, INK2, MUTED, GRID = "#1F2A30", "#3E4C55", "#6B7780", "#E3E7EA"
C = {"Fijo": "#8A939A", "Heurística": "#077184", "Q-Learning": "#C98F00"}
MK = {"Fijo": "s", "Heurística": "o", "Q-Learning": "^"}
CTRLS = ["Fijo", "Heurística", "Q-Learning"]
ESC = ["baja", "media", "desbalanceada", "alta"]
ESC_N = {"baja": "A. Baja (20 %)", "media": "B. Media (40 %)", "desbalanceada": "C. Desbalanceada (70/15 %)", "alta": "D. Alta (50 %)"}

d1 = pickle.load(open("reporte_exp.pkl", "rb"))
d3 = pickle.load(open("reporte_exp3.pkl", "rb"))
d4 = pickle.load(open("reporte_exp4.pkl", "rb"))
net = d1["net"]


def estilo(ax, grid_y=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, length=2.5)
    if grid_y:
        ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)


# ---------------- Figura 1: red de celdas del corredor ----------------
celdas = net["celdas"]          # cid -> (x, y, tipo, inter, acceso, linea_alto, grupo)
T = net["tipos"]
col_tipo = {T["ENTRADA"]: "#BFD3E6", T["SALIDA"]: "#F2D3BC", T["CAJON"]: "#55606A", T["ENLACE"]: "#C9D3B0"}


def es_zona(cid):   # últimas 3 celdas de un carril de entrada: zona de detección
    p = cid.split(":")
    return len(p) == 4 and p[1] == "in" and int(p[3]) >= 7


def dibujar_base(ax, s=16, alpha=1.0, zona=True):
    for tipo, col in col_tipo.items():
        pts = np.array([(c[0], c[1]) for c in celdas.values() if c[2] == tipo])
        ax.scatter(pts[:, 0], pts[:, 1], s=s, marker="s", c=col, lw=0, alpha=alpha, zorder=1)
    if zona:
        z = np.array([(c[0], c[1]) for cid, c in celdas.items() if es_zona(cid)])
        ax.scatter(z[:, 0], z[:, 1], s=s, marker="s", facecolor="none", edgecolor="#077184", lw=0.8, zorder=2)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


fig, ax = plt.subplots(figsize=(6.5, 3.55))
dibujar_base(ax, s=22)
alto = np.array([(celdas[c][0], celdas[c][1]) for c in net["semaforos"]])
ax.scatter(alto[:, 0], alto[:, 1], s=22, marker="s", facecolor="none", edgecolor="#E03131", lw=1.1, zorder=3)
off = {"I01": (-4.5, -9.5), "I02": (2.5, -9.0), "I06": (5.5, -3.5)}
for i, (x, y) in net["centros"].items():
    ax.text(x + off[i][0], y + off[i][1], i, fontsize=10, fontweight="bold", color=INK, ha="center")
for cid, (x, y, tipo, inter, acc, la, g) in celdas.items():   # nombre de cada acceso al inicio del carril de entrada
    p = cid.split(":")
    if len(p) == 4 and p[1] == "in" and p[3] == "0" and (inter, acc) not in {("I02", "NE"), ("I06", "SO")}:
        u = np.array(net["u"][inter][acc])
        q = np.array([x, y]) + 2.0 * u
        ax.text(q[0], q[1], acc, fontsize=6.5, color=MUTED, ha="center", va="center")
ax.annotate("tramo I01–I02: 29 celdas de enlace", xy=(80, -66.5), xytext=(74, -46), fontsize=7.5, color=INK2,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
ax.annotate("tramo I02–I06: 4 celdas", xy=(110.3, -55.5), xytext=(84, -37.5), fontsize=7.5, color=INK2,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
leg = [Patch(fc=col_tipo[T["ENTRADA"]], label="carril de entrada (10 celdas)"),
       Patch(fc=col_tipo[T["SALIDA"]], label="carril de salida"),
       Patch(fc=col_tipo[T["CAJON"]], label="cajón del cruce (2×2)"),
       Patch(fc=col_tipo[T["ENLACE"]], label="enlace entre cruces"),
       Patch(fc="none", ec="#077184", label="zona del detector (3 celdas)"),
       Patch(fc="none", ec="#E03131", label="línea de alto (semáforo)")]
ax.legend(handles=leg, loc="upper left", frameon=False, fontsize=7, ncol=1, bbox_to_anchor=(-0.01, 1.0),
          handlelength=1.1, handleheight=0.9)
fig.tight_layout(pad=0.2)
fig.savefig(OUT + "Figura_extra_corredor.png"); plt.close(fig)


# ---------------- Figura 4: las tres simulaciones (mismo escenario, semilla e instante) ----------------
LUZ = {"verde": "#2F9E44", "amarillo": "#F59F00", "rojo": "#E03131"}
T_SNAP = 1800
snap = pickle.load(open("./snap.pkl", "rb"))
fig, axes = plt.subplots(4, 3, figsize=(6.5, 6.55))
for r, esc in enumerate(ESC):
    for c, ctrl in enumerate(CTRLS):
        ax = axes[r, c]
        h = snap[(esc, ctrl)][T_SNAP - 1]; assert h["t"] == T_SNAP
        dibujar_base(ax, s=3.2, alpha=0.55, zona=False)
        v = np.array([(x, y) for x, y, e in h["veh"]]) if h["veh"] else np.zeros((0, 2))
        fila = np.array([e in ("detenido", "esperando") for _, _, e in h["veh"]], bool)
        if len(v):
            ax.scatter(v[~fila, 0], v[~fila, 1], s=4.2, marker="s", c="#3E4C55", lw=0, zorder=3)
            ax.scatter(v[fila, 0], v[fila, 1], s=4.2, marker="s", c="#D9480F", lw=0, zorder=3)
        for cid, (inter, g) in net["semaforos"].items():
            x, y = celdas[cid][0], celdas[cid][1]
            ax.scatter([x], [y], s=9, marker="o", facecolor="none", edgecolor=LUZ[h["luces"][(inter, g)]], lw=1.0, zorder=4)
        ax.text(0.01, 0.02, f"{int(fila.sum())} en fila · {h['externa']} sin poder entrar", transform=ax.transAxes, fontsize=6.6, color=INK2)
        if r == 0:
            ax.set_title(ctrl, fontsize=9, color=C[ctrl], fontweight="bold", pad=3)
        if c == 0:
            ax.text(-0.03, 0.5, ESC_N[esc], transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=7.6, color=INK)
leg = [Line2D([], [], ls="none", marker="s", ms=3.5, color="#3E4C55", label="vehículo avanzando"),
       Line2D([], [], ls="none", marker="s", ms=3.5, color="#D9480F", label="en fila (detenido o esperando)"),
       Line2D([], [], ls="none", marker="o", ms=4.5, mfc="none", mec=LUZ["verde"], label="luz verde"),
       Line2D([], [], ls="none", marker="o", ms=4.5, mfc="none", mec=LUZ["amarillo"], label="amarilla"),
       Line2D([], [], ls="none", marker="o", ms=4.5, mfc="none", mec=LUZ["rojo"], label="luz roja")]
fig.legend(handles=leg, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0.02, 0.035, 1, 1), h_pad=0.4, w_pad=0.2)
fig.savefig(OUT + "Figura_3_simulaciones.png"); plt.close(fig)


# ---------------- Figura 5: respuesta a la demanda + reparto del verde ----------------
bar = d4["barrido"]
assert (bar["colisiones"] == 0).all()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw={"width_ratios": [1.45, 1]})
g = bar.groupby(["factor", "controlador"])["espera_media_s"].agg(["mean", "std"]).reset_index()
for ctrl in CTRLS:
    s = g[g.controlador == ctrl]
    x = s.factor * 100
    a1.plot(x, s["mean"], marker=MK[ctrl], ms=3.8, lw=1.6, color=C[ctrl], label=ctrl)
    a1.fill_between(x, s["mean"] - s["std"], s["mean"] + s["std"], color=C[ctrl], alpha=0.12, lw=0)
a1.axvline(45, color=MUTED, lw=0.8, ls="--")
a1.text(44.2, 228, "saturación\n≈ 45 %", ha="right", va="top", fontsize=7, color=MUTED)
a1.set_xlabel("demanda simulada (% de la demanda real de los aforos)")
a1.set_ylabel("espera promedio por vehículo (s)")
a1.set_xticks([20, 30, 40, 45, 50, 55, 60])
a1.set_ylim(0, 260)
a1.legend(frameon=False, loc="upper left")
a1.set_title("(a) Espera según el nivel de demanda (5 semillas, ± 1 desv. est.)", loc="left", fontsize=8.3)
estilo(a1)
res = pd.concat([d1["resultados"], d1["alta"]])
des = res[res.escenario == "desbalanceada"].groupby("controlador")[["verde_medio_EO_s", "verde_medio_NS_s"]].mean()
xg = np.arange(2); w = 0.26
for k, ctrl in enumerate(CTRLS):
    vals = [des.loc[ctrl, "verde_medio_EO_s"], des.loc[ctrl, "verde_medio_NS_s"]]
    bb = a2.bar(xg + (k - 1) * (w + 0.02), vals, w, color=C[ctrl], label=ctrl)
    for b_, v_ in zip(bb, vals):
        a2.text(b_.get_x() + b_.get_width() / 2, v_ + 0.8, f"{v_:.0f}", ha="center", fontsize=7, color=INK2)
a2.set_xticks(xg, ["Eje del corredor\n(Este–Oeste, 70 %)", "Calles transversales\n(Norte–Sur, 15 %)"])
a2.set_ylabel("duración media de cada verde (s)")
a2.set_ylim(0, 52)
a2.set_title("(b) Reparto del verde en el escenario C", loc="left", fontsize=8.3)
estilo(a2)
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(OUT + "Figura_4_demanda_y_verde.png"); plt.close(fig)


# ---------------- Figura 6: diagnóstico de Q-Learning ----------------
cur = d1["curva"]
diag = d1["diag"]; vis = d1["visitas"]
fig = plt.figure(figsize=(6.5, 2.75))
a1 = fig.add_axes([0.075, 0.33, 0.30, 0.50]); a2 = fig.add_axes([0.50, 0.33, 0.20, 0.50]); a3 = fig.add_axes([0.81, 0.33, 0.17, 0.50])
dif = cur["espera_media_s"] - cur["espera_heuristica_s"]
col_esc = {"baja": "#9DB7C2", "media": "#4F7F90", "desbalanceada": "#1E4B5B"}
a1.bar(cur["episodio"], dif, color=[col_esc[e] for e in cur["escenario"]], width=0.8)
a1.axhline(0, color=INK2, lw=0.8)
a1.set_xlabel("episodio (ε baja de 0.30 a 0.02)", fontsize=7.5)
a1.set_ylabel("Q − heurística (s)", fontsize=7.5)
a1.set_title("(a) Espera de Q menos la de la\nheurística, misma semilla", loc="left", fontsize=8)
a1.legend(handles=[Patch(fc=col_esc[e], label=n) for e, n in [("baja", "escenario A"), ("media", "B"), ("desbalanceada", "C")]],
          frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(-0.02, -0.25), fontsize=7, handlelength=0.9, columnspacing=0.8)
estilo(a1)
cats = []
for i in ["I01", "I02", "I06"]:
    v = vis[i]; m = np.minimum(v.n_mantener, v.n_cambiar)
    cats.append([(m == 0).mean() * 100, ((m >= 1) & (m < 5)).mean() * 100, (m >= 5).mean() * 100])
cats = np.array(cats)
cols = ["#C9CFD3", "#8FB3BF", "#077184"]
labs = ["una acción nunca probada", "ambas probadas < 5 veces", "ambas probadas ≥ 5 veces"]
left = np.zeros(3)
for k in range(3):
    a2.barh([0, 1, 2], cats[:, k], left=left, color=cols[k], label=labs[k], height=0.62)
    for j in range(3):
        if cats[j, k] > 15:
            a2.text(left[j] + cats[j, k] / 2, j, f"{cats[j, k]:.0f} %", ha="center", va="center", fontsize=6.8, color=INK)
    left += cats[:, k]
a2.set_yticks([0, 1, 2], [f"{i} · {len(vis[i])}" for i in ["I01", "I02", "I06"]], fontsize=7)
a2.invert_yaxis(); a2.set_xlim(0, 100); a2.set_xticks([0, 50, 100], ["0", "50", "100 %"])
a2.set_title("(b) Estados visitados según\nsu experiencia", loc="left", fontsize=8)
a2.legend(frameon=False, fontsize=6.6, loc="upper left", bbox_to_anchor=(-0.42, -0.16), ncol=1, handlelength=0.9)
estilo(a2, grid_y=False)
orig = diag.groupby("escenario").motivo.value_counts(normalize=True).unstack().reindex(ESC) * 100
mot = [("aprendida", "#C98F00", "aprendida (tabla Q)"), ("sin experiencia -> heurística", "#C9CFD3", "sin experiencia: heurística"),
       ("H3 verde máximo", "#6B7780", "verde máximo (50 s)")]
bottom = np.zeros(4)
for m, col, lab in mot:
    vals = orig[m].values
    a3.bar(range(4), vals, bottom=bottom, color=col, label=lab, width=0.62)
    for j in range(4):
        if vals[j] > 9:
            a3.text(j, bottom[j] + vals[j] / 2, f"{vals[j]:.0f}", ha="center", va="center", fontsize=6.8, color=INK)
    bottom += vals
a3.set_xticks(range(4), ["A", "B", "C", "D"]); a3.set_ylim(0, 100); a3.set_yticks([0, 50, 100], ["0", "50", "100 %"])
a3.set_title("(c) Origen de cada\ndecisión al evaluar", loc="left", fontsize=8)
a3.legend(frameon=False, fontsize=6.6, loc="upper left", bbox_to_anchor=(-0.55, -0.16), ncol=1, handlelength=0.9)
estilo(a3)
fig.savefig(OUT + "Figura_5_diagnostico_q.png"); plt.close(fig)

# ---------------- Datos para tablas y texto ----------------
res = pd.concat([d1["resultados"], d1["alta"]])
blo = d4["bloqueos"]
res = res.merge(blo[["escenario", "controlador", "semilla", "bloqueo_%"]], on=["escenario", "controlador", "semilla"])
tab = res.groupby(["escenario", "controlador"]).agg(
    espera=("espera_media_s", "mean"), espera_sd=("espera_media_s", "std"), viaje=("viaje_medio_s", "mean"),
    completaron=("completaron", "mean"), fila=("fila_media", "mean"), fila_max=("fila_max", "mean"),
    sin_entrar=("en_fila_externa", "mean"), cambios=("cambios_fase", "mean"), bloqueo=("bloqueo_%", "mean"),
    eje=("espera_eje_s", "mean"), trans=("espera_transversal_s", "mean"), colisiones=("colisiones", "sum"))
tab.to_csv(OUT + "tabla_resultados.csv")
print(tab.round(1).to_string())
print("colisiones totales:", int(res["colisiones"].sum()), "corridas:", len(res))
diag["coincide"] = diag.q_cambia == diag.heur_cambia
a = diag[diag.motivo == "aprendida"]
print("coincidencia aprendidas:", a.groupby("escenario").coincide.mean().round(3).to_dict())
dis = a[~a.coincide]
print("desacuerdos Q mantiene:", dis.groupby("escenario").apply(lambda x: (~x.q_cambia).mean()).round(3).to_dict())
print("recompensa:", d1["recompensa"].groupby("escenario")[["Heurística", "Q-Learning"]].mean().round(3).to_dict())
print(d3["variantes"].groupby(["variante", "escenario"])["espera_media_s"].agg(["mean", "std"]).round(1).unstack().to_string())
print("barrido sin entrar:", bar.groupby(["factor", "controlador"])["en_fila_externa"].mean().round(1).unstack().to_string())
for i, v in vis.items():
    n = v.n_mantener + v.n_cambiar
    print(i, len(v), int(n.sum()), round(n.mean(), 1), float(n.median()))
