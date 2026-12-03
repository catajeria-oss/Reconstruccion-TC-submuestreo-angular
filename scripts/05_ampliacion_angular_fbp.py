import argparse
from pathlib import Path
import numpy as np
import torch
from _comun_experimentos_tc import NIVELES_EXTRA, reconstruir_fbp, calcular_metricas, elegir_rango, npz_escalar, guardar_csv
from _unet_residual_2canales import cargar_modelo, construir_entrada


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--referencia-npz', type=Path, required=True)
    parser.add_argument('--salida', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--factor-salida', type=float, default=1.0)
    parser.add_argument('--clip-entrada', type=float)
    parser.add_argument('--data-range', type=float)
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    with np.load(args.referencia_npz, allow_pickle=False) as datos:
        referencia = np.asarray(datos['referencia'], dtype=np.float32)
        rango = elegir_rango(datos, args.data_range)
        sop = str(npz_escalar(datos, 'SOPInstanceUID', ''))
        paciente = str(npz_escalar(datos, 'PatientID', ''))
    modelo = None
    if args.checkpoint:
        dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        modelo = cargar_modelo(args.checkpoint, dispositivo)
    filas = []
    for n in NIVELES_EXTRA:
        fbp, sino = reconstruir_fbp(referencia, n, rango)
        registro = dict(referencia=referencia, FBP=fbp, sinograma=sino, n_proyecciones=n,
                        PatientID=paciente, SOPInstanceUID=sop, data_range=rango,
                        motor='ampliacion_simulada_scikit_image')
        filas.append(dict(PatientID=paciente, SOPInstanceUID=sop, n_proyecciones=n, metodo='FBP',
                          **calcular_metricas(referencia, fbp, rango)))
        if modelo is not None:
            fbp_entrada = np.clip(fbp, 0, args.clip_entrada) if args.clip_entrada is not None else fbp
            with torch.no_grad():
                dl_sin_recortar = modelo(construir_entrada(fbp_entrada, n).to(dispositivo)).cpu().numpy()[0, 0] * args.factor_salida
            dl = np.clip(dl_sin_recortar, 0, rango).astype(np.float32)
            registro['DL'] = dl
            registro['factor_salida'] = args.factor_salida
            registro['extrapolacion_unet'] = True
            filas.append(dict(PatientID=paciente, SOPInstanceUID=sop, n_proyecciones=n, metodo='DL_extrapolacion',
                              **calcular_metricas(referencia, dl, rango)))
        np.savez_compressed(args.salida / f'ampliacion_n{n:04d}.npz', **registro)
        print('Nivel completado:', n)
    guardar_csv(filas, args.salida / 'metricas_ampliacion.csv')


if __name__ == '__main__':
    main()
