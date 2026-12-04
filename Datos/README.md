# Datos del proyecto

Todos los archivos son CSV (UTF-8, coma como separador). Se generaron a partir del código de
`Python/` (`red.py`, `controladores.py`, `simulacion.py`) y de las corridas de `Python/experimentos.py`
y `Experimentos_reporte/`; **no** provienen del Excel original de aforos. Si el equipo conserva ese
Excel, se puede agregar aquí como `aforos_originales.xlsx`.

## Entradas del modelo
| Archivo | Contenido |
|---|---|
| `demanda_base_entradas.csv` | Demanda base por punto de entrada (vehículos/hora) del corredor. |
| `matriz_od_I01.csv` | Matriz origen-destino de la intersección I01. |
| `od_I02_probabilidades.csv`, `od_I06_probabilidades.csv` | Probabilidades de giro/destino en I02 e I06. |
| `escenarios_demanda.csv` | Los 4 escenarios: baja, media, desbalanceada y alta (factor de demanda del eje y de las transversales, y vehículos/hora resultantes). |
| `parametros.csv` | Parámetros de los controladores (verdes fijos, amarillo 3 s, todo rojo 2 s, pesos y umbrales de la heurística, hiperparámetros de Q-Learning). |

## Resultados
| Archivo | Contenido |
|---|---|
| `resultados_corridas.csv` | Una fila por corrida (escenario × controlador × semilla 11, 22, 33, 44, 55): espera media en s. 3600 pasos, calentamiento 300. |
| `resultados_resumen.csv` | Media, desviación estándar y mejora porcentual respecto a Tiempo Fijo (Tabla 2 del reporte). |
| `entrenamiento_curva.csv` | Curva de entrenamiento de Q-Learning (30 episodios, semillas 1000–1029). |
| `recompensa_por_semilla.csv` | Recompensa acumulada por semilla de entrenamiento. |
| `diagnostico_decisiones_q.csv` | Diagnóstico de las decisiones aprendidas por Q-Learning (Figura 5). |
| `variantes_qlearning.csv` | Variantes: otras semillas de entrenamiento y sin observación del vecino. |
| `barrido_demanda.csv` | Barrido de demanda del 20 % al 60 % por controlador. |
| `bloqueos_entre_cruces.csv` | Métricas por corrida (espera, fila, volumen, ocupación, colisiones, % de bloqueo entre cruces) para los 4 escenarios. |

Para regenerar `resultados_corridas.csv` y `resultados_resumen.csv`:
`cd Python && python experimentos.py` (agrega `--rapido` para omitir Q-Learning).
