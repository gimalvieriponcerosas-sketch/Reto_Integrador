import cv2
import numpy as np
import tensorflow as tf
import random
import time
from datetime import datetime
# Cargar modelo entrenado

interprete = tf.lite.Interpreter(
  model_path="modelo.tflite"
)
interprete.allocate_tensors()
entrada = interprete.get_input_details()
salida = interprete.get_output_details()
# Variables iniciales

temperatura = 23.0
humedad = 50.0
lecturas = 0
automatico = True
ultimo_tiempo = 0
while True:
  # Simular sensor cada segundo

  if time.time() - ultimo_tiempo >= 1:
    ultimo_tiempo = time.time()
    if automatico:
      temperatura += random.uniform(-0.4, 0.6)
      humedad += random.uniform(-1, 1)
    temperatura = round(
      np.clip(temperatura, 10, 40), 1
    )
    humedad = round(
      np.clip(humedad, 20, 90), 1
    )
    lecturas += 1
  # Prediccion con TensorFlow Lite

  dato = np.array(
    [[temperatura]], dtype=np.float32
  )
  interprete.set_tensor(
    entrada[0]["index"], dato
  )
  interprete.invoke()
  probabilidad = interprete.get_tensor(
    salida[0]["index"]
  )[0][0]
  alerta = probabilidad >= 0.5
  # Crear panel visual

  panel = np.zeros((550, 900, 3), dtype=np.uint8)
  if alerta:
    panel[:] = (25, 25, 170)
    estado = "ALERTA: TEMPERATURA EXCESIVA"
    color_led = (0, 0, 255)
  else:
    panel[:] = (20, 140, 35)
    estado = "TEMPERATURA NORMAL"
    color_led = (0, 70, 0)
  blanco = (255, 255, 255)
  cv2.putText(
    panel, "SENATI - MONITOREO INTELIGENTE",
    (30, 45), cv2.FONT_HERSHEY_SIMPLEX,
    0.95, blanco, 2
  )
  cv2.putText(
    panel, "TensorFlow Lite + Sensor virtual",
    (30, 85), cv2.FONT_HERSHEY_SIMPLEX,
    0.7, blanco, 1
  )
  cv2.putText(
    panel, f"Lectura #{lecturas}",
    (30, 125), cv2.FONT_HERSHEY_SIMPLEX,
    0.7, blanco, 1
  )
  # Mostrar temperatura

  cv2.putText(
    panel, f"{temperatura:.1f} C",
    (40, 230), cv2.FONT_HERSHEY_SIMPLEX,
    3, blanco, 5
  )
  # Mostrar humedad

  cv2.putText(
    panel, f"Humedad: {humedad:.1f}%",
    (40, 280), cv2.FONT_HERSHEY_SIMPLEX,
    1, blanco, 2
  )
  # Mostrar estado

  cv2.putText(
    panel, estado,
    (40, 330), cv2.FONT_HERSHEY_SIMPLEX,
    0.9, blanco, 2
  )
  # Barra de temperatura

  cv2.rectangle(
    panel, (40, 355), (850, 385),
    blanco, 2
  )
  ancho = int(temperatura / 40 * 810)
  cv2.rectangle(
    panel, (40, 355), (40 + ancho, 385),
    blanco, -1
  )
  # Marcar limite de 25 grados

  limite = 40 + int(25 / 40 * 810)
  cv2.line(
    panel, (limite, 345), (limite, 395),
    (0, 255, 255), 3
  )
  cv2.putText(
    panel, "Limite: 25 C",
    (40, 420), cv2.FONT_HERSHEY_SIMPLEX,
    0.7, blanco, 2
  )
  cv2.putText(
    panel,
    f"Prob. alerta: {probabilidad*100:.2f}%",
    (40, 455), cv2.FONT_HERSHEY_SIMPLEX,
    0.8, blanco, 2
  )
  # LED virtual

  cv2.circle(
    panel, (780, 190), 40, color_led, -1
  )
  cv2.circle(
    panel, (780, 190), 40, blanco, 2
  )
  cv2.putText(
    panel, "LED ON" if alerta else "LED OFF",
    (725, 260), cv2.FONT_HERSHEY_SIMPLEX,
    0.7, blanco, 2
  )
  modo = "AUTOMATICO" if automatico else "MANUAL"
  cv2.putText(
    panel, f"Modo: {modo}",
    (570, 455), cv2.FONT_HERSHEY_SIMPLEX,
    0.7, blanco, 2
  )
  cv2.putText(
    panel,
    "W: Subir | S: Bajar | A: Modo | G: Guardar | Q: Salir",
    (30, 520), cv2.FONT_HERSHEY_SIMPLEX,
    0.65, blanco, 1
  )
  cv2.imshow("Monitor virtual SENATI", panel)
  tecla = cv2.waitKey(50) & 0xFF
  if tecla == ord("w"):
    automatico = False
    temperatura = round(min(40, temperatura + 0.1), 1)
  elif tecla == ord("s"):
    automatico = False
    temperatura = round(max(10, temperatura - 0.1), 1)
  elif tecla == ord("a"):
    automatico = not automatico
  elif tecla == ord("g"):
    nombre = datetime.now().strftime(
      "evidencia_%Y%m%d_%H%M%S.png"
    )
    cv2.imwrite(nombre, panel)
    print("Evidencia guardada:", nombre)
  elif tecla == ord("q"):
    break
cv2.destroyAllWindows()
