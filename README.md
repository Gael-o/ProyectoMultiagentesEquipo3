# Reto SEMEX · Control Semafórico Adaptativo Multiagente

**Curso:** TC2008B · Modelación de Sistemas Multiagentes con Gráficas Computacionales (Grupo 306)  
**Socio Formador:** SEMEX  

Simulación multiagente en Python y visualización 3D en tiempo real en Unity de un corredor vial compuesto por tres intersecciones reales aledañas al Tecnológico de Monterrey, comparando control semafórico de **Tiempo Fijo**, **Heurística adaptativa** y **Aprendizaje por Refuerzo (Q-Learning)**.

---

## Integrantes del Equipo

* **Damián Alejandro Gómez Mena**
* **David Rangel Monsiváis**
* **Gael Alexander Zaragoza Torres**
* **José Daniel Salazar Cavazos**
* **José Andrés Fajardo Martínez**

---

## Descripción General de la Solución

El sistema modela un corredor conectado de **3 intersecciones** (`I01`: García Roel / Garza Sada / Del Estado / Tec; `I02`: García Roel / Junco de la Vega; `I06`: Revolución / Covarrubias) discretizado en **318 celdas** donde cada paso de simulación equivale a **1 segundo**:

* **Agentes Vehículo (reactivos):** Avanzan celda por celda respetando distancia de seguridad, luz verde en línea de alto y reserva del cajón central para evitar bloqueos y colisiones.
* **Detectores (entorno):** 12 sensores virtuales (uno por carril de entrada, cubriendo las 3 celdas previas a la línea de alto) que miden volumen ($V$), ocupación ($O$), longitud de fila ($Q$) y tiempo de espera ($E$) en una ventana móvil de 60 segundos.
* **Agentes Semáforo (reglas o aprendizaje):** Deciden cuándo terminar la fase verde manteniendo fases de seguridad fijas (amarillo de 3 s y todo rojo de 2 s). Se implementaron tres políticas:
  1. **Fijo:** Ciclos predeterminados sin lectura de detectores.
  2. **Heurística:** Calcula un índice de prioridad $H = \sum h$ a partir de los 4 indicadores de los detectores y cambia de fase bajo reglas $H_1\text{–}H_4$ (mínimo 10 s, máximo 50 s de verde).
  3. **Q-Learning:** Tres agentes independientes aprendiendo simultáneamente con tabla $Q(s,a)$, decisiones cada 5 s y observación de saturación del cruce vecino.
* **Visualización en Unity:** Arquitectura desacoplada donde Python ejecuta toda la lógica y métricas, y Unity actúa como cliente visual en tiempo real mediante sockets TCP y mensajes JSON.

---

## Organización del Repositorio

```text
ProyectoMultiagentesEquipo3/
├── Python/                  # Código fuente modular de la simulación y servidor TCP
├── Notebooks/               # Notebooks de Jupyter/Colab (.ipynb) con experimentos y entrenamiento
├── Codigo_Unity/            # Script cliente en C# (ClienteCorredorCubos.cs) y mapa JSON
├── Prefabs_y_Escenario/     # Paquetes de Unity (.unitypackage) de prefabs y escena completa
├── Datos/                   # Parámetros de red, aforos reales, matrices OD y CSVs de corridas
├── Graficas_Y_Tablas/       # Gráficas comparativas y tablas de resultados
├── Presentacion_Final/      # Presentación final realizada ante SEMEX
├── Documentacion_final/     # Reporte técnico final en formato PDF
└── Video_Unity/             # Video demostrativo de la simulación conectada en Unity