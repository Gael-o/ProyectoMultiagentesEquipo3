from collections import Counter
import numpy as np
import pandas as pd
from red import GRUPOS, ENLACES, LARGO_CARRIL

# @title
# ===== 4. Agente controlador semafórico =====
VERDE, AMARILLO, TODO_ROJO, ROJO = "verde", "amarillo", "todo_rojo", "rojo"

# Parámetros modificables de la política de tiempos fijos (1 paso = 1 s)
TIEMPOS_VERDE = {
    "I01": {"EO": 25, "NS": 25},
    "I02": {"EO": 30, "NS": 30},
    "I06": {"SO-NE": 25, "NO-SE": 25},
}
AMARILLO_S = 3
TODO_ROJO_S = 2


class ControladorSemaforico:
    """Agente controlador de una intersección. La política base es de TIEMPOS FIJOS."""

    def __init__(self, inter, grupos, verde, amarillo=AMARILLO_S, todo_rojo=TODO_ROJO_S):
        self.inter = inter
        self.grupos = list(grupos)
        self.verde = dict(verde)
        self.amarillo, self.todo_rojo = amarillo, todo_rojo
        self.secuencia = []
        for g in self.grupos:
            self.secuencia += [(VERDE, g), (AMARILLO, g), (TODO_ROJO, None)]
        self.i_fase, self.t_fase = 0, 0          # estado actual y tiempo transcurrido en la fase
        self.detectores = {g: [] for g in self.grupos}   # los asigna la simulación
        self.cambios = []                        # (paso, fase, grupo) cada vez que cambia la fase
        self.duracion_verdes = []                # (grupo, duración) de cada verde terminado

    # ---------- estado ----------
    @property
    def fase(self):
        return self.secuencia[self.i_fase][0]

    @property
    def grupo_fase(self):
        return self.secuencia[self.i_fase][1]

    def permite_paso(self, grupo):
        return self.fase == VERDE and self.grupo_fase == grupo

    def luz(self, grupo):
        """Color que ve el grupo: verde, amarillo o rojo (el todo rojo se ve como rojo)."""
        return self.fase if (self.grupo_fase == grupo and self.fase in (VERDE, AMARILLO)) else ROJO

    # ---------- política ----------
    def terminar_verde(self, sim):
        """Política FIJA: termina el verde al cumplirse su duración. La heurística sobrescribe este método."""
        return self.t_fase >= self.verde[self.grupo_fase]

    def _fin_de_fase(self, sim):
        if self.fase == VERDE:
            return self.terminar_verde(sim)
        return self.t_fase >= (self.amarillo if self.fase == AMARILLO else self.todo_rojo)

    # ---------- dinámica ----------
    def step(self, sim):
        self.t_fase += 1
        if self._fin_de_fase(sim):
            if self.fase == VERDE:
                self.duracion_verdes.append((self.grupo_fase, self.t_fase))
            self.i_fase = (self.i_fase + 1) % len(self.secuencia)
            self.t_fase = 0
            self.cambios.append((sim.t, self.fase, self.grupo_fase))
        self.verificar_seguridad()

    def verificar_seguridad(self):
        verdes = [g for g in self.grupos if self.permite_paso(g)]
        assert len(verdes) <= 1, f"{self.inter}: movimientos incompatibles en verde {verdes}"


def crear_controladores_fijos(red, tiempos=None, clase=ControladorSemaforico, **kwargs):
    """Crea un controlador por intersección y lo conecta con sus líneas de alto."""
    tiempos = tiempos or TIEMPOS_VERDE
    ctrls = []
    for nombre, I in red.inter.items():
        grupos = list(tiempos[nombre].keys())
        ctrl = clase(nombre, grupos, tiempos[nombre], **kwargs)
        for cids in I.entrada.values():
            red.celdas[cids[-1]].semaforo = ctrl
        ctrls.append(ctrl)
    return ctrls

# @title
# ===== 6. Heurística: controlador actuado por prioridad =====
PESOS = {"v": 0.2, "o": 0.2, "q": 0.3, "e": 0.3}
REFS = {"V": 1800.0, "Q": LARGO_CARRIL, "E": 300.0}
G_MIN, G_MAX, DELTA = 10, 50, 0.1


def prioridad_carril(V, O, Q, E, pesos=PESOS, refs=REFS):
    """h_d = w_v·V/V_ref + w_o·O/100 + w_q·Q/Q_ref + w_e·E/E_ref"""
    return (pesos["v"] * V / refs["V"] + pesos["o"] * O / 100
            + pesos["q"] * Q / refs["Q"] + pesos["e"] * E / refs["E"])


def prioridad_grupo(detectores, pesos=PESOS, refs=REFS):
    """H_g = suma de h_d de los carriles del grupo, con las mediciones de la ventana móvil."""
    return sum(prioridad_carril(d.volumen(), d.ocupacion(), d.fila, d.espera, pesos, refs) for d in detectores)


def decidir_cambio(t_verde, H_verde, H_rojo, g_min=G_MIN, g_max=G_MAX, delta=DELTA):
    """Reglas H1–H4. Devuelve (cambiar: bool, motivo: str)."""
    if t_verde < g_min:
        return False, "H1 verde mínimo"
    if H_rojo <= 0:
        return False, "H2 sin demanda en rojo"
    if t_verde >= g_max:
        return True, "H3 verde máximo"
    if H_rojo > H_verde + delta:
        return True, "H4 mayor prioridad"
    return False, "mantener"


class ControladorHeuristico(ControladorSemaforico):
    """Hereda fases y seguridad del controlador fijo; solo cambia la decisión de terminar el verde."""

    def __init__(self, *args, g_min=G_MIN, g_max=G_MAX, delta=DELTA, pesos=PESOS, refs=REFS, **kwargs):
        super().__init__(*args, **kwargs)
        self.g_min, self.g_max, self.delta, self.pesos, self.refs = g_min, g_max, delta, pesos, refs
        self.decisiones = []      # (paso, motivo, H_verde, H_rojo) cada vez que termina un verde
        self.serie_H = []         # (paso, {grupo: H}) para graficar

    def H(self, grupo):
        return prioridad_grupo(self.detectores[grupo], self.pesos, self.refs)

    def terminar_verde(self, sim):
        actual = self.grupo_fase
        otro = next(g for g in self.grupos if g != actual)
        H_verde, H_rojo = self.H(actual), self.H(otro)
        self.serie_H.append((sim.t, {actual: H_verde, otro: H_rojo}))
        cambiar, motivo = decidir_cambio(self.t_fase, H_verde, H_rojo, self.g_min, self.g_max, self.delta)
        if cambiar:
            self.decisiones.append((sim.t, motivo, H_verde, H_rojo))
        return cambiar


def crear_controladores_heuristicos(red):
    return crear_controladores_fijos(red, clase=ControladorHeuristico)

# @title
# ===== Q1. Agente controlador Q-Learning =====
# Hiperparámetros: se fijan UNA vez, antes de ver resultados, y son los mismos en las 3 intersecciones.
DECISION_S = 5              # el agente decide cada 5 s (después del verde mínimo)
ALFA_MIN = 0.1              # tasa de aprendizaje: 1/n(s,a) al principio, nunca menor que 0.1
GAMMA = 0.9                 # descuento por cada bloque de 5 s
EPS_INICIAL, EPS_FINAL = 0.30, 0.02   # exploración ε-greedy, decae linealmente durante el entrenamiento
P_GUIA = 0.5                # exploración guiada: al explorar, la mitad de las veces se sigue a la heurística
LAMBDA_EQ = 0.5             # peso del término de equidad
LAMBDA_CAMBIO = 1.0         # penalización por cada cambio de fase
E_EQ_REF = 60.0             # 60 s de espera del peor carril = 1 punto de castigo (× λ_eq) por segundo
UMBRAL_SPILLBACK = 8        # fila (de 10 celdas) en el acceso vecino a partir de la cual se considera "llena"
MANTENER, CAMBIAR = 0, 1

# Cortes de discretización (fijados con el significado de cada medición, no con el desempeño)
CORTES_Q = (1, 3)           # fila máx. del grupo:   0 | 1-2 | >=3
CORTES_O = (35, 65)         # ocupación media (%):   <35 | 35-65 | >65
CORTES_V = (600,)           # volumen del grupo:     <600 | >=600 veh/h
CORTES_T = (20, 35)         # segundos de verde:     10-19 | 20-34 | >=35
CORTES_H = (-DELTA, DELTA)  # H_rojo - H_verde:      verde manda | empate | rojo manda

# Detectores de la intersección VECINA que reciben el tráfico que sale de cada intersección (por los ENLACES)
VECINOS = {i: [f"D-{ib}-{eb}" for (ia, _), (ib, eb) in ENLACES.items() if ia == i] for i in ("I01", "I02", "I06")}


def nivel(x, cortes):
    """Índice del intervalo en que cae x: 0, 1, ..., len(cortes)."""
    return int(np.searchsorted(cortes, x, side="right"))


class TablaQ:
    """Tabla Q de un agente: estado (tupla) -> [Q(s, mantener), Q(s, cambiar)]. Se inicia en 0."""
    def __init__(self):
        self.q, self.n = {}, {}

    def valores(self, s):
        return self.q.get(s, (0.0, 0.0))

    def visitas(self, s):
        return self.n.get(s, (0, 0))

    def actualizar(self, s, a, objetivo):
        q, n = list(self.valores(s)), list(self.visitas(s))
        n[a] += 1
        alfa = max(ALFA_MIN, 1.0 / n[a])
        q[a] += alfa * (objetivo - q[a])
        self.q[s], self.n[s] = tuple(q), tuple(n)

    def __len__(self):
        return len(self.q)


class ControladorQ(ControladorHeuristico):
    """Agente Q-Learning de una intersección.
    - Hereda fases, amarillo, todo rojo y verificación de seguridad (no se tocan).
    - Hereda de la heurística el cálculo de H (para la exploración guiada y la variable H del estado).
    - Solo cambia `terminar_verde`: en cada punto de decisión elige mantener o cambiar con su tabla Q."""

    def __init__(self, *args, tabla=None, entrenar=False, epsilon=0.0, guiada=True, usar_H=True,
                 rng=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.tabla = tabla if tabla is not None else TablaQ()
        self.entrenar, self.epsilon = entrenar, epsilon
        self.guiada, self.usar_H = guiada, usar_H
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._pendiente = None          # (estado, acción) de la última decisión, esperando su recompensa
        self._r_acum, self._pasos = 0.0, 0
        self.recompensa_total = 0.0
        self.n_decisiones = self.n_heuristica = 0
        self.acciones = Counter()       # motivo de cada decisión: aprendida, explora, H1, H3...

    # ---------- percepción: estado discreto con V, O y Q de los detectores ----------
    def _nivel_grupo(self, grupo):
        ds = self.detectores[grupo]
        Q = max(d.fila for d in ds)
        O = float(np.mean([d.ocupacion() for d in ds]))
        V = sum(d.volumen() for d in ds)
        return nivel(Q, CORTES_Q), nivel(O, CORTES_O), nivel(V, CORTES_V)

    def _spillback(self, sim):
        vec = [d for d in sim.detectores if d.id in VECINOS[self.inter]]
        return int(any(d.fila >= UMBRAL_SPILLBACK for d in vec))

    def estado(self, sim):
        verde = self.grupo_fase
        rojo = next(g for g in self.grupos if g != verde)
        s = (self.grupos.index(verde), *self._nivel_grupo(verde), *self._nivel_grupo(rojo),
             nivel(self.t_fase, CORTES_T), self._spillback(sim))
        if self.usar_H:
            s += (nivel(self.H(rojo) - self.H(verde), CORTES_H),)
        return s

    # ---------- recompensa (se acumula en cada paso) ----------
    def recompensa_paso(self):
        ds = [d for g in self.grupos for d in self.detectores[g]]
        fila = sum(d.fila for d in ds) / LARGO_CARRIL
        equidad = max(d.espera_max for d in ds) / E_EQ_REF
        return -(fila + LAMBDA_EQ * equidad)

    def step(self, sim):
        fase_antes = self.i_fase
        super().step(sim)
        r = self.recompensa_paso()
        if self.i_fase != fase_antes and self.fase == AMARILLO:     # acaba de terminar un verde
            r -= LAMBDA_CAMBIO
        self._r_acum += (GAMMA ** (self._pasos / DECISION_S)) * r
        self._pasos += 1
        self.recompensa_total += r

    # ---------- decisión ----------
    def _accion_heuristica(self, H_verde, H_rojo):
        return CAMBIAR if (H_rojo > 0 and H_rojo > H_verde + self.delta) else MANTENER

    def _cerrar_transicion(self, s_nuevo):
        """Actualiza Q de la decisión anterior con lo que se acumuló desde entonces (Q-learning, SMDP)."""
        if self._pendiente is not None and self.entrenar:
            s, a = self._pendiente
            descuento = GAMMA ** (self._pasos / DECISION_S)
            objetivo = self._r_acum + descuento * max(self.tabla.valores(s_nuevo))
            self.tabla.actualizar(s, a, objetivo)
        self._r_acum, self._pasos = 0.0, 0

    def terminar_verde(self, sim):
        t = self.t_fase
        actual = self.grupo_fase
        otro = next(g for g in self.grupos if g != actual)
        H_verde, H_rojo = self.H(actual), self.H(otro)
        self.serie_H.append((sim.t, {actual: H_verde, otro: H_rojo}))

        # Restricciones duras heredadas de la heurística (no las aprende: son de seguridad/servicio)
        if t < self.g_min:
            return False                                      # H1 verde mínimo
        forzado = H_rojo > 0 and t >= self.g_max             # H3 verde máximo (solo si alguien espera)
        if not forzado and (t - self.g_min) % DECISION_S != 0:
            return False                                      # entre puntos de decisión se mantiene

        s = self.estado(sim)
        self._cerrar_transicion(s)
        if forzado:
            a, motivo = CAMBIAR, "H3 verde máximo"
        elif self.entrenar and self.rng.random() < self.epsilon:
            if self.guiada and self.rng.random() < P_GUIA:
                a, motivo = self._accion_heuristica(H_verde, H_rojo), "explora (heurística)"
            else:
                a, motivo = int(self.rng.integers(2)), "explora (azar)"
        else:
            q, n = self.tabla.valores(s), self.tabla.visitas(s)
            if min(n) == 0:                                   # alguna acción nunca se probó en este estado:
                if self.guiada:                               # su Q (= 0) no significa nada todavía
                    a, motivo = self._accion_heuristica(H_verde, H_rojo), "sin experiencia -> heurística"
                    self.n_heuristica += 1
                elif max(n) == 0:
                    a, motivo = int(self.rng.integers(2)), "sin experiencia -> azar"
                else:
                    a, motivo = int(np.argmin(n)), "sin experiencia -> prueba la otra"
            else:
                a, motivo = int(np.argmax(q)), "aprendida"
        self._pendiente = (s, a)
        self.n_decisiones += 1
        self.acciones[motivo] += 1
        if a == CAMBIAR:
            self.decisiones.append((sim.t, motivo, H_verde, H_rojo))
        return a == CAMBIAR


# --- Entrenamiento: 30 episodios de 1 hora, semillas distintas a las de evaluación ---
EPISODIOS = 30
SEMILLA_ENTRENAMIENTO = 1000          # episodio k usa la semilla 1000 + k (las de evaluación son 11-55)
ORDEN_ESCENARIOS = ["baja", "media", "desbalanceada"]   # se intercalan: 10 episodios de cada uno

VARIANTES_Q = {   # para verificar si usar la heurística realmente cambia algo
    "Q puro":             {"guiada": False, "usar_H": False},
    "Q + guía":           {"guiada": True,  "usar_H": False},
    "Q + H en estado":    {"guiada": False, "usar_H": True},
    "Q + guía + H":       {"guiada": True,  "usar_H": True},
}


def crear_controladores_q(tablas, entrenar=False, epsilon=0.0, guiada=True, usar_H=True, rng=None):
    """Fábrica para SimulacionCorredor: un ControladorQ por intersección, cada uno con SU tabla."""
    def crear(red):
        ctrls = []
        for nombre, I in red.inter.items():
            q = ControladorQ(nombre, list(TIEMPOS_VERDE[nombre]), TIEMPOS_VERDE[nombre], tabla=tablas[nombre],
                             entrenar=entrenar, epsilon=epsilon, guiada=guiada, usar_H=usar_H, rng=rng)
            for cids in I.entrada.values():
                red.celdas[cids[-1]].semaforo = q
            ctrls.append(q)
        return ctrls
    return crear


def entrenar_q(guiada=True, usar_H=True, episodios=EPISODIOS, semilla=SEMILLA_ENTRENAMIENTO, verbose=False):
    """Entrena una tabla Q por intersección. Devuelve las tablas y la curva de aprendizaje."""
    from simulacion import SimulacionCorredor, demanda_escenario, PASOS_EXPERIMENTO, CALENTAMIENTO
    tablas = {i: TablaQ() for i in ("I01", "I02", "I06")}
    rng = np.random.default_rng(semilla)
    curva = []
    for k in range(episodios):
        eps = EPS_INICIAL + (EPS_FINAL - EPS_INICIAL) * k / max(1, episodios - 1)
        clave = ORDEN_ESCENARIOS[k % len(ORDEN_ESCENARIOS)]
        sim = SimulacionCorredor(demanda_vph=demanda_escenario(clave), semilla=semilla + k, registrar_historial=False,
                                 crear_controladores=crear_controladores_q(tablas, True, eps, guiada, usar_H, rng))
        sim.ejecutar(PASOS_EXPERIMENTO)
        r = sim.resumen(desde=CALENTAMIENTO)
        curva.append({"episodio": k + 1, "escenario": clave, "epsilon": eps,
                      "recompensa": sum(c.recompensa_total for c in sim.controladores) / PASOS_EXPERIMENTO,
                      "espera_media_s": r["espera_media_s"],
                      "estados": {c.inter: len(c.tabla) for c in sim.controladores}})
        if verbose:
            print(f"  ep {k+1:>2} {clave:<13} ε={eps:.2f}  recompensa/s={curva[-1]['recompensa']:7.3f}  "
                  f"espera={r['espera_media_s']:5.1f} s  estados={curva[-1]['estados']}")
    return tablas, pd.DataFrame(curva)

