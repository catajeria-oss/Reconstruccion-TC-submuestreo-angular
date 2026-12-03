from pathlib import Path
import numpy as np
from skimage.transform import radon, iradon
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

NIVELES_13 = (10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 120, 150, 180)
NIVELES_EXTRA = (240, 360, 540, 720, 900, 1200)


def leer_dicom(ruta):
    import pydicom
    ds = pydicom.dcmread(str(ruta))
    pixeles = ds.pixel_array.astype(np.float32)
    pendiente = float(getattr(ds, 'RescaleSlope', 1.0))
    intercepto = float(getattr(ds, 'RescaleIntercept', 0.0))
    hu = pixeles * pendiente + intercepto
    relleno = getattr(ds, 'PixelPaddingValue', None)
    if relleno is not None:
        hu[pixeles == float(relleno)] = -1000.0
    return hu, str(getattr(ds, 'PatientID', '')), str(getattr(ds, 'SOPInstanceUID', ''))


def normalizar_hu(hu, modo):
    hu = np.asarray(hu, dtype=np.float32)
    if modo == 'atenuacion_4_071':
        return ((np.clip(hu, -1000.0, 3071.0) + 1000.0) / 1000.0).astype(np.float32), 4.071
    if modo == 'escala_0_1':
        return np.clip((hu + 1000.0) / 2000.0, 0.0, 1.0).astype(np.float32), 1.0
    raise ValueError('Normalización desconocida: ' + modo)


def reconstruir_fbp(referencia, n, rango):
    imagen = np.asarray(referencia, dtype=np.float32)
    if imagen.ndim != 2 or imagen.shape[0] != imagen.shape[1]:
        raise ValueError('FBP requiere una imagen 2D cuadrada')
    if not 1 <= int(n):
        raise ValueError('Número de proyecciones no válido')
    theta = np.linspace(0.0, 180.0, int(n), endpoint=False)
    sino = radon(imagen, theta=theta, circle=False)
    fbp = iradon(sino, theta=theta, filter_name='ramp', circle=False, output_size=imagen.shape[0])
    return np.clip(fbp, 0.0, rango).astype(np.float32), sino.astype(np.float32)


def calcular_metricas(ref, rec, rango):
    ref = np.asarray(ref, dtype=np.float32)
    rec = np.asarray(rec, dtype=np.float32)
    if ref.shape != rec.shape or ref.ndim != 2 or min(ref.shape) < 7:
        raise ValueError('Dimensiones incompatibles o ROI demasiado pequeña')
    if not np.isfinite(ref).all() or not np.isfinite(rec).all():
        raise ValueError('Se encontraron píxeles no finitos')
    if not np.isfinite(rango) or rango <= 0:
        raise ValueError('Se requiere un data_range positivo')
    return {
        'PSNR': float(peak_signal_noise_ratio(ref, rec, data_range=float(rango))),
        'SSIM': float(structural_similarity(ref, rec, data_range=float(rango))),
        'MAE': float(np.mean(np.abs(ref - rec))),
    }


def npz_escalar(datos, clave, defecto=None):
    if clave not in datos.files:
        return defecto
    arr = np.asarray(datos[clave])
    if arr.ndim != 0:
        return defecto
    valor = arr.item()
    if isinstance(valor, bytes):
        return valor.decode('utf-8', errors='replace')
    return valor


def elegir_rango(datos, rango_explicito):
    if rango_explicito is not None:
        return float(rango_explicito)
    for clave in ('data_range', 'rango_datos', 'RANGO_DATOS'):
        v = npz_escalar(datos, clave)
        if v is not None and float(v) > 0:
            return float(v)
    raise ValueError('Falta data_range en NPZ; especifica --data-range 1.0 o 4.071 según el procesamiento real')


def clave_imagen(datos, candidatos):
    for clave in candidatos:
        if clave in datos.files:
            return np.asarray(datos[clave], dtype=np.float32)
    return None


def guardar_csv(filas, destino, columnas=None):
    import pandas as pd
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    tabla = pd.DataFrame(filas, columns=columnas) if columnas else pd.DataFrame(filas)
    tabla.to_csv(destino, index=False, encoding='utf-8-sig')
    return tabla
