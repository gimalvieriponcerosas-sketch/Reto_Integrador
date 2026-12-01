import tensorflow as tf
import numpy as np
from pathlib import Path
tf.keras.utils.set_random_seed(42)
# 1. Generar datos de entrenamiento
x = np.random.uniform(10, 40, (1000, 1)).astype("float32")
# 0 = Normal
# 1 = Alerta
y = (x > 25).astype("float32")
# 2. Separar entrenamiento y evaluacion
x_train = x[:800]
y_train = y[:800]
x_test = x[800:]
y_test = y[800:]
# 3. Crear la red neuronal
modelo = tf.keras.Sequential([
  tf.keras.Input(shape=(1,)),
  tf.keras.layers.Rescaling(1.0, offset=-25.0),
  tf.keras.layers.Dense(8, activation="relu"),
  tf.keras.layers.Dense(8, activation="relu"),
  tf.keras.layers.Dense(1, activation="sigmoid")
])
# 4. Compilar el modelo
modelo.compile(
  optimizer="adam",
  loss="binary_crossentropy",
  metrics=["accuracy"]
)
# 5. Entrenar
modelo.fit(
  x_train,
  y_train,
  epochs=100,
  batch_size=32,
  verbose=1
)
# 6. Evaluar
perdida, precision = modelo.evaluate(
  x_test, y_test, verbose=0
)
print("Exactitud:", precision * 100, "%")
# 7. Guardar modelo original
modelo.save("modelo.keras")
# 8. Convertir a TensorFlow Lite
conv = tf.lite.TFLiteConverter.from_keras_model(modelo)
archivo = Path("modelo.tflite")
archivo.write_bytes(conv.convert())
print("Bytes:", archivo.stat().st_size)
# 9. Cargar modelo TensorFlow Lite
interprete = tf.lite.Interpreter(
  model_path=str(archivo)
)
interprete.allocate_tensors()
entrada = interprete.get_input_details()
salida = interprete.get_output_details()
# 10. Probar temperaturas
temperaturas = [15, 20, 24.9, 25, 25.1, 30, 40]
print("\nRESULTADOS DE TENSORFLOW LITE")
for temperatura in temperaturas:
  dato = np.array(
    [[temperatura]], dtype=np.float32
  )
  interprete.set_tensor(
    entrada[0]["index"], dato
  )
  interprete.invoke()
  resultado = interprete.get_tensor(
    salida[0]["index"]
  )[0][0]
  estado = "ALERTA" if resultado >= 0.5 else "NORMAL"
  print(
    f"{temperatura} C | "
    f"Probabilidad: {resultado:.4f} | "
    f"{estado}"
  )
