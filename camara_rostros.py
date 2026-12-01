import cv2

# Cargar el modelo preentrenado
detector = cv2.CascadeClassifier(
  cv2.data.haarcascades +
  "haarcascade_frontalface_default.xml"
)

# Abrir la camara
cam = cv2.VideoCapture(0)
try:
  while cam.isOpened():
    ok, frame = cam.read()
    if not ok:
      break

    # Convertir a escala de grises y mejorar el contraste
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gris = cv2.equalizeHist(gris)

    # Subir minNeighbors reduce detecciones falsas. minSize evita detectar
    # detalles pequeños del fondo como si fueran rostros.
    rostros = detector.detectMultiScale(
      gris,
      scaleFactor=1.15,
      minNeighbors=8,
      minSize=(80, 80)
    )
   
    # Dibujar rectangulos
    for x, y, w, h in rostros:
      cv2.rectangle(frame, (x, y),
             (x+w, y+h), (0, 255, 0), 3)
      cv2.putText(frame, "Rostro detectado",
            (x, max(20, y-10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2)
      
    # Contador de personas detectadas
    cv2.putText(frame, f"Rostros: {len(rostros)}",
          (10, 30),
          cv2.FONT_HERSHEY_SIMPLEX,
          1, (0, 255, 0), 2)
    cv2.imshow("SENATI - Deteccion facial", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break
finally:
  cam.release()
  cv2.destroyAllWindows()
