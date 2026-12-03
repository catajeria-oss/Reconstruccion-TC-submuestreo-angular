import argparse
from pathlib import Path
import numpy as np
from _comun_experimentos_tc import NIVELES_13, leer_dicom, normalizar_hu, reconstruir_fbp, calcular_metricas, guardar_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dicom', type=Path, required=True)
    parser.add_argument('--salida', type=Path, required=True)
    parser.add_argument('--normalizacion', choices=('atenuacion_4_071', 'escala_0_1'), default='atenuacion_4_071')
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    hu, paciente, sop = leer_dicom(args.dicom)
    ref, rango = normalizar_hu(hu, args.normalizacion)
    filas = []
    for n in NIVELES_13:
        fbp, sino = reconstruir_fbp(ref, n, rango)
        archivo = args.salida / f'fbp_n{n:04d}.npz'
        np.savez_compressed(archivo, referencia=ref, FBP=fbp, sinograma=sino, n_proyecciones=n,
                            PatientID=paciente, SOPInstanceUID=sop, data_range=rango,
                            normalizacion=args.normalizacion, motor='radon_iradon_skimage_simulado')
        filas.append(dict(PatientID=paciente, SOPInstanceUID=sop, n_proyecciones=n,
                          metodo='FBP', **calcular_metricas(ref, fbp, rango)))
        print(n, archivo)
    guardar_csv(filas, args.salida / 'metricas_fbp_13_niveles.csv')


if __name__ == '__main__':
    main()
