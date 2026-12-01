import cv2
import numpy as np
import tensorflow as tf
# Cargar modelo entrenado
interprete = tf.lite.Interpreter(
  model_path="modelo.tflite"
)
interprete.allocate_tensors()
entrada = interprete.get_input_details()
salida = interprete.get_output_details()
# Temperatura inicial
temperatura = 20.0
while True:
  # Ejecutar prediccion
  dato = np.array([[temperatura]], dtype=np.float32)
  interprete.set_tensor(entrada[0]["index"], dato)
  interprete.invoke()
  probabilidad = interprete.get_tensor(
    salida[0]["index"]
  )[0][0]
  alerta = probabilidad >= 0.5
  estado = "ALERTA" if alerta else "NORMAL"
  color = (0, 0, 255) if alerta else (0, 255, 0)
  # Crear panel visual
  panel = np.zeros((450, 750, 3), dtype=np.uint8)
  panel[:] = (35, 25, 15)
  cv2.putText(panel, "SENATI - MACHINE LEARNING",
        (40, 50), cv2.FONT_HERSHEY_SIMPLEX,
        1, (255, 255, 255), 2)
  cv2.putText(panel, f"{temperatura:.1f} C",
        (180, 170), cv2.FONT_HERSHEY_SIMPLEX,
        2.8, color, 5)
  cv2.rectangle(panel, (100, 210),
         (650, 280), color, 3)
  cv2.putText(panel, estado,
        (240, 260), cv2.FONT_HERSHEY_SIMPLEX,
        1.5, color, 3)
  cv2.putText(panel,
        f"Probabilidad: {probabilidad * 100:.2f}%",
        (100, 330), cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (255, 255, 255), 2)
  cv2.putText(panel, "W: Subir | S: Bajar | Q: Salir",
        (80, 410), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (200, 200, 200), 2)
  cv2.imshow("Monitor inteligente", panel)
  tecla = cv2.waitKey(100) & 0xFF
  if tecla == ord("w"):
    temperatura = min(40, temperatura + 0.1)
  elif tecla == ord("s"):
    temperatura = max(10, temperatura - 0.1)
  elif tecla == ord("q"):
    break
cv2.destroyAllWindows()
