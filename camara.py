import cv2

# Abrir la camara
cam = cv2.VideoCapture(0)
if not cam.isOpened():
  print("No se pudo abrir la camara")
  cam.release()
  exit()
try:
  while cam.isOpened():

    # Capturar un fotograma
    ok, frame = cam.read()
    if not ok:
      break

    # Mostrar video en tiempo real
    cv2.imshow("Camara", frame)

    # Presionar Q para salir
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break
finally:
  cam.release()
  cv2.destroyAllWindows()

