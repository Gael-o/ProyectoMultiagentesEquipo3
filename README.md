# Reto SEMEX · Control Semafórico Adaptativo Multiagente

**Curso:** TC2008B · Modelación de Sistemas Multiagentes con Gráficas Computacionales (Grupo 306)
**Socio Formador:** SEMEX · **Equipo 3**

Simulación multiagente en Python y visualización 3D en tiempo real en Unity de un corredor vial compuesto por tres intersecciones reales aledañas al Tecnológico de Monterrey, comparando control semafórico de **Tiempo Fijo**, **Heurística adaptativa** y **Aprendizaje por Refuerzo (Q-Learning)**.

## Integrantes del Equipo

* Damián Alejandro Gómez Mena
* David Rangel Monsiváis
* Gael Alexander Zaragoza Torres
* José Daniel Salazar Cavazos
* José Andrés Fajardo Martínez

## Enlaces

| Entregable | Ubicación |
|---|---|
| Reporte técnico final (PDF) | `Documentacion_final/Equipo3_SEMEX_ReporteFinal.pdf` |
| Presentación final | `Presentacion_Final/` |
| Video de Unity conectado a Python | `Video_Unity/Video_unity.mp4` |
| Simulación baja | https://youtu.be/VtoCQ7MRSc8 |
| Simulación media | https://youtu.be/wkDyk5DNUuE |
| Simulación desbalanceada | https://youtu.be/ETZVd3EzDmA |
| Simulación alta | https://youtu.be/KKzeOwzGhDo |
| Proyecto final de Unity (Google Drive) | https://drive.google.com/drive/folders/1D0QzAFh_imDUb1mDfF0obwY5lsa66wpX?usp=sharing |
| Notebook (Colab/Jupyter) | `Notebooks/Corredor_AgentesTrafico_SEMEX (2).ipynb` |

## Descripción de la solución

El sistema modela un corredor de **3 intersecciones** (`I01`: García Roel / Garza Sada / Del Estado / Tec; `I02`: García Roel / Junco de la Vega; `I06`: Revolución / Covarrubias) discretizado en **318 celdas**; cada paso de simulación equivale a **1 segundo**.

* **Agentes Vehículo (reactivos):** avanzan celda por celda respetando distancia de seguridad, luz verde en la línea de alto y reserva del cajón central para evitar bloqueos y colisiones.
* **Detectores (entorno):** 12 sensores virtuales (uno por carril de entrada, 3 celdas previas a la línea de alto) que miden volumen (V), ocupación (O), longitud de fila (Q) y tiempo de espera (E) en una ventana móvil de 60 s.
* **Agentes Semáforo:** deciden cuándo terminar la fase verde; amarillo de 3 s y todo rojo de 2 s son fijos. Tres políticas:
  1. **Fijo:** ciclos predeterminados sin leer detectores (verdes de 25 s en I01, 30 s en I02 y 25 s en I06).
  2. **Heurística:** índice de prioridad H a partir de los 4 indicadores (pesos 0.2 / 0.2 / 0.3 / 0.3) y reglas H1–H4; verde mínimo 10 s, máximo 50 s.
  3. **Q-Learning:** tres agentes independientes con tabla Q(s,a), decisiones cada 5 s y observación de la saturación del cruce vecino (γ = 0.9, α = max(0.1, 1/n), ε de 0.30 a 0.02; 30 episodios de entrenamiento).
* **Separación de responsabilidades:** **Python decide** (lógica, controladores y métricas), **C# conecta** (cliente TCP) y **Unity muestra** (visualización 3D).

## Resultados (espera media por vehículo, s; media de 5 semillas)

| Escenario | Fijo | Heurística | Q-Learning |
|---|---|---|---|
| A. Baja | 21.55 | 16.88 (−21.7 %) | 19.32 (−10.3 %) |
| B. Media | 33.58 | 19.74 (−41.2 %) | 23.36 (−30.4 %) |
| C. Desbalanceada | 31.70 | 14.82 (−53.3 %) | 17.64 (−44.4 %) |
| D. Alta | 90.16 | 94.93 (+5.3 %) | 54.98 (−39.0 %) |

Detalle por corrida en `Datos/resultados_corridas.csv` y `Datos/resultados_resumen.csv`; figuras y tablas en `Graficas_Y_Tablas/`.

## Organización del repositorio

```text
ProyectoMultiagentesEquipo3/
├── README.md
├── requirements.txt            # dependencias de Python
├── Python/                     # simulación modular, controladores, servidor TCP y experimentos
├── Notebooks/                  # notebook de Colab/Jupyter (código completo del modelo)
├── Codigo_Unity/            # ClienteCorredorCubos.cs y mapa_corredor.json
├── Prefabs_Escenario/        # reto 2.unitypackage (prefabs y escena)
├── Datos/                      # parámetros, demanda, matrices OD y CSV de resultados (ver Datos/README.md)
├── Experimentos/ # scripts que reproducen los resultados nuevos del reporte
├── Graficas_Y_Tablas/          # Figuras 1–5, Tablas 1–4 y videos de simulación
├── Presentacion_Final/         # presentación ante SEMEX
├── Documentacion_final/        # reporte técnico final (PDF)
└── Video_Unity/                # video de la simulación conectada a Unity
```

Archivos de `Python/`: `red.py` (geometría y celdas), `agentes.py` (vehículos y detectores), `controladores.py` (Fijo, Heurística, Q-Learning y entrenamiento), `simulacion.py` (motor y escenarios), `server.py` (servidor TCP), `exportar_mapa.py` (genera `mapa_corredor.json`), `test_cliente.py` (prueba del servidor sin Unity) y `experimentos.py` (reproduce las tablas de resultados).

## Instalación

1. Python 3.11 o superior.
2. Dependencias: `pip install -r requirements.txt` (numpy, pandas, matplotlib).
3. Para la visualización: Unity 6 (la escena se construyó en Unity 6; el cliente es `Codigo_Unity/ClienteCorredorCubos.cs`).

## Ejecución

### 1. Simulación y experimentos en Python (sin Unity)

```bash
cd Python
python experimentos.py            # tablas de resultados -> ../Datos/ (varios minutos por el entrenamiento de Q)
python experimentos.py --rapido   # omite Q-Learning (~20 s)
```

Parámetros en `Python/simulacion.py` (`ESCENARIOS`, `PASOS_EXPERIMENTO` = 3600, `CALENTAMIENTO` = 300, `SEMILLAS` = 11, 22, 33, 44, 55) y en `Python/controladores.py` (verdes, pesos y umbrales de la heurística, hiperparámetros de Q-Learning). Listados en `Datos/parametros.csv`.

También se puede abrir el notebook en Google Colab y ejecutar todas las celdas.

### 2. Conexión Python ↔ Unity

1. Generar el mapa: `cd Python && python exportar_mapa.py` (crea `mapa_corredor.json`; ya hay una copia en `Codigo_Unity/`).
2. Iniciar el servidor: `cd Python && python server.py` (escucha en `127.0.0.1:5000`; con el controlador **Q** entrena 30 episodios antes de simular).
3. Opcional, probar sin Unity: `python test_cliente.py`.
4. En Unity: abrir el proyecto final descargado de Google Drive (ver Enlaces), o bien crear un proyecto e importar `Prefabs_Escenario/reto 2.unitypackage` (Assets → Import Package → Custom Package), agregar `Codigo_Unity/ClienteCorredorCubos.cs` a un objeto vacío de la escena y copiar `mapa_corredor.json` a la raíz del proyecto de Unity (o poner la ruta completa en `Ruta Json Mapa`).
5. En el Inspector del script asignar `Prefabs Vehiculos` y `Prefab Semaforo` (de los prefabs importados), y elegir `Escenario` (`baja`, `media`, `desbalanceada`, `alta`), `Controlador` (`Fijo`, `Heurística`, `Q`) y `Semilla`.
6. Dejar el servidor corriendo y presionar **Play**; Unity envía `RESET` y luego `STEP` cada `Intervalo Paso` segundos.

Protocolo: JSON por línea sobre TCP; comandos `PING`, `RESET`, `STEP`, `STATE`.

### 3. Reproducir los experimentos del reporte

Ver `Experimentos/README.txt` (orden de ejecución de los scripts, figuras y videos).

## Notas

* El proyecto completo de Unity se comparte como enlace externo de descarga en Google Drive (ver la tabla de Enlaces y `Prefabs_Escenario/Link_unity_final.txt`). El resto de los archivos pesados (presentación ~32 MB y videos) no superan el límite de 100 MB de GitHub, por lo que no se usa Git LFS.
* Los CSV de `Datos/` se generaron a partir del código y de las corridas del equipo (ver `Datos/README.md`).
