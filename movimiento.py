import cv2

# 1. Abrir la camara
cam = cv2.VideoCapture(0)

# 2. Inicializar el fondo de referencia
fondo = None
try:
  while cam.isOpened():
    ok, frame = cam.read()
    if not ok:
      break

    # 3. Convertir a escala de grises
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 4. Reducir el ruido de la imagen
    suave = cv2.GaussianBlur(gris, (21, 21), 0)

    # 5. Guardar el primer fotograma
    if fondo is None:
      fondo = suave.copy()

    # 6. Calcular la diferencia
    delta = cv2.absdiff(fondo, suave)

    # 7. Aplicar umbral binario
    _, mascara = cv2.threshold(
      delta, 30, 255, cv2.THRESH_BINARY
    )

    # 8. Ampliar las regiones detectadas
    mascara = cv2.dilate(mascara, None, iterations=2)

    # 9. Preparar las cuatro vistas del mismo tamaño para verlas juntas
    alto_panel, ancho_panel = 240, 320
    original_panel = cv2.resize(frame, (ancho_panel, alto_panel))
    gris_panel = cv2.cvtColor(
      cv2.resize(gris, (ancho_panel, alto_panel)), cv2.COLOR_GRAY2BGR
    )
    delta_panel = cv2.cvtColor(
      cv2.resize(delta, (ancho_panel, alto_panel)), cv2.COLOR_GRAY2BGR
    )
    mascara_panel = cv2.cvtColor(
      cv2.resize(mascara, (ancho_panel, alto_panel)), cv2.COLOR_GRAY2BGR
    )

    # Poner un titulo en cada panel
    paneles = [
      (original_panel, "1. Camara original"),
      (gris_panel, "2. Escala de grises"),
      (delta_panel, "3. Diferencia"),
      (mascara_panel, "4. Mascara de movimiento"),
    ]
    for imagen, titulo in paneles:
      cv2.putText(imagen, titulo, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                  0.55, (0, 255, 0), 2)

    fila_superior = cv2.hconcat([original_panel, gris_panel])
    fila_inferior = cv2.hconcat([delta_panel, mascara_panel])
    tablero = cv2.vconcat([fila_superior, fila_inferior])
    cv2.imshow("Deteccion de movimiento - 4 vistas", tablero)

    # 10. Presionar Q para salir
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break
finally:
  cam.release()
  cv2.destroyAllWindows()
