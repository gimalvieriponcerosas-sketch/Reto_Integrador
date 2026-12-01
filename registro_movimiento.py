import cv2
import pandas as pd
from datetime import datetime
from bokeh.plotting import figure, output_file, show
from bokeh.models import ColumnDataSource, HoverTool
# 1. Inicializar variables
cam = cv2.VideoCapture(0)
fondo = None
inicio = None
eventos = []
if not cam.isOpened():
  print("No se pudo abrir la camara")
  cam.release()
  exit()
try:
  while cam.isOpened():
    ok, frame = cam.read()
    if not ok:
      break
    # 2. Preprocesamiento
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    suave = cv2.GaussianBlur(gris, (21, 21), 0)
    if fondo is None:
      fondo = suave.copy()
    # 3. Mascara de movimiento
    delta = cv2.absdiff(fondo, suave)
    _, mascara = cv2.threshold(
      delta, 30, 255, cv2.THRESH_BINARY
    )
    mascara = cv2.dilate(
      mascara, None, iterations=2
    )
    # 4. Detectar contornos
    contornos, _ = cv2.findContours(
      mascara,
      cv2.RETR_EXTERNAL,
      cv2.CHAIN_APPROX_SIMPLE
    )
    movimiento = False
    for contorno in contornos:
      if cv2.contourArea(contorno) < 1500:
        continue
      movimiento = True
      x, y, w, h = cv2.boundingRect(contorno)
      cv2.rectangle(
        frame, (x, y), (x+w, y+h),
        (0, 255, 0), 2
      )
    # 5. Registrar inicio y fin
    ahora = datetime.now()
    if movimiento:
      estado = "MOVIMIENTO DETECTADO"
      color = (0, 0, 255)
      if inicio is None:
        inicio = ahora
        print("Inicio:", inicio)
    else:
      estado = "SIN MOVIMIENTO"
      color = (0, 255, 0)
      if inicio is not None:
        fin = ahora
        segundos = (fin - inicio).total_seconds()
        eventos.append([inicio, fin, segundos])
        print("Fin:", fin)
        print("Duracion:", segundos, "segundos")
        inicio = None
    # 6. Mostrar estado y fecha
    cv2.putText(
      frame, estado, (10, 30),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.7, color, 2
    )
    cv2.putText(
      frame,
      ahora.strftime("%d/%m/%Y %H:%M:%S"),
      (10, 60),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6, (255, 255, 255), 2
    )
    cv2.imshow("SENATI - Monitor de movimiento", frame)
    cv2.imshow("Mascara", mascara)
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break
except KeyboardInterrupt:
  print("\nInterrupcion recibida. Guardando los eventos...")
finally:
  # Registrar el ultimo evento si sigue activo
  if inicio is not None:
    fin = datetime.now()
    segundos = (fin - inicio).total_seconds()
    eventos.append([inicio, fin, segundos])
  cam.release()
  cv2.destroyAllWindows()
# 7. Exportar los registros a CSV
tabla = pd.DataFrame(
  eventos,
  columns=["inicio", "fin", "segundos"]
)
tabla.to_csv("movimiento.csv", index=False)
print("\nREGISTRO DE MOVIMIENTOS")
print(tabla)
print("Total de eventos:", len(tabla))
# 8. Generar grafico interactivo
if not tabla.empty:
  fuente = ColumnDataSource(tabla)
  grafico = figure(
    title="SENATI - Registro de movimiento",
    x_axis_type="datetime",
    x_axis_label="Hora",
    y_axis_label="Movimiento",
    height=350,
    sizing_mode="stretch_width",
    y_range=(0, 1.2)
  )
  grafico.quad(
    left="inicio",
    right="fin",
    bottom=0,
    top=1,
    color="red",
    alpha=0.8,
    source=fuente
  )
  grafico.add_tools(HoverTool(
    tooltips=[
      ("Inicio", "@inicio{%H:%M:%S}"),
      ("Fin", "@fin{%H:%M:%S}"),
      ("Duracion", "@segundos{0.00} segundos")
    ],
    formatters={
      "@inicio": "datetime",
      "@fin": "datetime"
    }
  ))
  output_file("reporte_movimiento.html")
  show(grafico)
else:
  print("No se registraron movimientos")
