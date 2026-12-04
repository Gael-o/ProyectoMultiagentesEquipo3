# Experimentos del reporte final - Reto SEMEX (TC2008B, Gpo 306)


Estos scripts reproducen los resultados nuevos del reporte (escenario D, diagnóstico de
Q-Learning, variantes, barrido de demanda, Figuras 3 a 5 y los cuatro videos).
corredor.py es el código del notebook del equipo; los demás lo ejecutan completo y
después corren sus experimentos.

Orden (en la misma carpeta; en Colab, subir todos los archivos y correr con !python):

  1. python reporte_exp.py     -> reporte_exp.pkl   (demanda alta, diagnóstico de Q, recompensa)
  2. python reporte_exp3.py    -> reporte_exp3.pkl  (variantes: semillas de entrenamiento, sin vecino)
  3. python reporte_exp4.py    -> reporte_exp4.pkl  (barrido de 20 % a 60 % y bloqueos)
  4. python sim_snap.py        -> snap.pkl          (las 12 simulaciones de 30 min para figuras y videos)
  5. python figuras.py         -> fig/ (Figuras 3, 4 y 5, tabla_resultados.csv)
  6. python videos.py          -> video/ (necesita ffmpeg; usa la fuente Inter o DejaVu)

Cada paso tarda de unos segundos a varios minutos. Los pasos 1 a 4 vuelven a entrenar
Q-Learning con las mismas semillas, así que los números deben coincidir con el reporte.
Las Figuras 1 y 2 (arquitectura e integración con Unity) son diagramas y no se generan aquí.

Dependencias: `pip install -r ../requirements.txt` (y `ffmpeg` solo para `videos.py`).
