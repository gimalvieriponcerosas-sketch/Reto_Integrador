import subprocess
import sys
from pathlib import Path


CARPETA_PROYECTO = Path(__file__).resolve().parent

MODULOS = {
    "1": "app.py",
    "2": "rostros.py",
    "3": "camara.py",
    "4": "camara_rostros.py",
    "5": "movimiento.py",
    "6": "registro_movimiento.py",
    "7": "temperatura.py",
    "8": "monitor_vistual.py",
}


def mostrar_menu():
    print("\n=== PROYECTO INTEGRADO SENATI ===")
    print("1. Procesar imagen")
    print("2. Detectar rostros en fotografia")
    print("3. Capturar video")
    print("4. Detectar rostros en vivo")
    print("5. Detectar movimiento")
    print("6. Registrar eventos y generar reporte")
    print("7. Entrenar y convertir modelo")
    print("8. Monitor inteligente virtual")
    print("0. Salir")


def ejecutar_modulo(opcion):
    nombre = MODULOS.get(opcion)
    if nombre is None:
        print("Opcion no valida.")
        return

    ruta = CARPETA_PROYECTO / nombre
    if not ruta.is_file():
        print(f"No se encontro el modulo: {ruta}")
        return

    print(f"\nEjecutando {nombre}...")
    try:
        subprocess.run(
            [sys.executable, str(ruta)],
            cwd=str(CARPETA_PROYECTO),
            check=False,
        )
    except KeyboardInterrupt:
        print("\nModulo cerrado.")
    except Exception as error:
        print(f"No se pudo ejecutar el modulo: {error}")


def main():
    while True:
        mostrar_menu()
        opcion = input("\nSeleccione una opcion: ").strip()

        if opcion == "0":
            print("Programa finalizado.")
            break

        ejecutar_modulo(opcion)


if __name__ == "__main__":
    main()
