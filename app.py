import cv2
from pathlib import Path


carpeta = Path(__file__).resolve().parent
ruta = carpeta / "fotos.jpg"

if not ruta.is_file():
    raise FileNotFoundError(
      f"No se encontro la imagen: {ruta}"
    )

img = cv2.imread(str(ruta))
if img is None:
    raise FileNotFoundError(f"No se pudo abrir la imagen: {ruta}")
 
print(img.shape)
cv2.imshow("Imagen original", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
alto, ancho = gris.shape
nuevo_ancho = 480
nuevo_alto = max(1, round(alto * nuevo_ancho / ancho))
reducida = cv2.resize(gris, (nuevo_ancho, nuevo_alto))
cv2.imwrite(str(carpeta / "foto_gris.jpg"), reducida)

cv2.imshow("Imagen original", reducida)
cv2.waitKey(0)
cv2.destroyAllWindows()