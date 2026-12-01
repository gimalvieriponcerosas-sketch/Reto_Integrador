import cv2
# 1. Cargar la imagen


img = cv2.imread("rostros.jpg")

if img is None:
  raise FileNotFoundError("No se encontro foto.jpg")

# 2. Convertir a escala de grises
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 3. Cargar el clasificador Haar Cascade
detector = cv2.CascadeClassifier(
  cv2.data.haarcascades +
  "haarcascade_frontalface_default.xml"

)

# 4. Detectar rostros

faces = detector.detectMultiScale(
  gris,
  scaleFactor=1.1,
  minNeighbors=5,
  minSize=(30, 30)
)

# 5. Dibujar rectangulos
for x, y, w, h in faces:
  cv2.rectangle(img, (x, y), (x+w, y+h),
         (0, 255, 0), 3)

# 6. Contar rostros
print("Rostros detectados:", len(faces))

# 7. Guardar resultado
cv2.imwrite("rostros_detectados.jpg", img)

# 8. Mostrar resultado

cv2.imshow("Deteccion de rostros", img)
cv2.waitKey(0)
cv2.destroyAllWindows()