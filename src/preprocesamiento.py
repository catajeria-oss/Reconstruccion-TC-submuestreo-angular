import argparse
from pathlib import Path
import numpy as np

HU_MIN = -1000.0
HU_MAX = 1000.0
LUNG_CENTER = -600.0
LUNG_WIDTH = 1500.0


def leer_dicom(ruta):
    import pydicom
    dicom = pydicom.dcmread(str(ruta))
    if str(getattr(dicom, "Modality", "")) != "CT":
        raise ValueError("El archivo seleccionado no corresponde a modalidad CT")
    pixeles = dicom.pixel_array.astype(np.float32)
    slope = float(getattr(dicom, "RescaleSlope", 1.0))
    intercept = float(getattr(dicom, "RescaleIntercept", 0.0))
    hu = pixeles * slope + intercept
    if hu.ndim != 2:
        raise ValueError("Se requiere un corte DICOM bidimensional")
    return hu.astype(np.float32)


def normalizar_hu(hu, minimo=HU_MIN, maximo=HU_MAX):
    hu = np.asarray(hu, dtype=np.float32)
    if minimo >= maximo or not np.isfinite(hu).all():
        raise ValueError("Intervalo o imagen HU inválidos")
    return ((np.clip(hu, minimo, maximo) - minimo) / (maximo - minimo)).astype(np.float32)


def ventana_hu(hu, centro=LUNG_CENTER, ancho=LUNG_WIDTH):
    if ancho <= 0:
        raise ValueError("El ancho de ventana debe ser positivo")
    inferior = centro - ancho / 2.0
    superior = centro + ancho / 2.0
    return normalizar_hu(hu, inferior, superior)


def guardar_corte(ruta_dicom, ruta_salida):
    origen = Path(ruta_dicom)
    destino = Path(ruta_salida)
    hu = leer_dicom(origen)
    referencia = normalizar_hu(hu)
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destino, referencia=referencia, hu=hu, ventana_pulmonar=ventana_hu(hu))
    return destino


def main():
    parser = argparse.ArgumentParser(description="Preprocesar un corte CT DICOM a HU y [0, 1]")
    parser.add_argument("--dicom", required=True, type=Path)
    parser.add_argument("--salida", required=True, type=Path)
    args = parser.parse_args()
    resultado = guardar_corte(args.dicom, args.salida)
    print(f"Archivo procesado: {resultado}")


if __name__ == "__main__":
    main()
