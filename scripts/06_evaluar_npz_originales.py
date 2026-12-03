import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from _comun_experimentos_tc import npz_escalar, elegir_rango, clave_imagen, calcular_metricas, guardar_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resultados', type=Path, required=True)
    parser.add_argument('--salida', type=Path, required=True)
    parser.add_argument('--data-range', type=float)
    parser.add_argument('--solo-niveles-originales', action='store_true')
    args = parser.parse_args()
    if not args.resultados.is_dir():
        raise FileNotFoundError(args.resultados)
    niveles_originales = {10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 120, 150, 180}
    filas = []
    errores = []
    vistos = set()
    for ruta in sorted(args.resultados.rglob('*.npz')):
        try:
            with np.load(ruta, allow_pickle=False) as datos:
                n = npz_escalar(datos, 'n_proyecciones')
                if n is None:
                    continue
                n = int(n)
                if args.solo_niveles_originales and n not in niveles_originales:
                    continue
                paciente = str(npz_escalar(datos, 'PatientID', ''))
                if not paciente:
                    paciente = next((x for x in ruta.parts if x.startswith('LIDC-IDRI-')), '')
                sop = str(npz_escalar(datos, 'SOPInstanceUID', ''))
                ref = clave_imagen(datos, ('referencia', 'REF', 'reference'))
                if ref is None:
                    errores.append(dict(archivo=str(ruta), problema='Sin referencia'))
                    continue
                rango = elegir_rango(datos, args.data_range)
                for metodo in ('FBP', 'CS', 'DL'):
                    reconstruida = clave_imagen(datos, (metodo,))
                    if reconstruida is None:
                        continue
                    llave = (paciente, sop, n, metodo)
                    if llave in vistos:
                        errores.append(dict(archivo=str(ruta), problema='Caso-método-nivel duplicado: ' + str(llave)))
                        continue
                    vistos.add(llave)
                    filas.append(dict(PatientID=paciente, SOPInstanceUID=sop, n_proyecciones=n, metodo=metodo,
                                      archivo=str(ruta), data_range=rango,
                                      **calcular_metricas(ref, reconstruida, rango)))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errores.append(dict(archivo=str(ruta), problema=str(exc)))
    args.salida.mkdir(parents=True, exist_ok=True)
    guardar_csv(filas, args.salida / 'metricas_por_corte.csv',
                ['PatientID','SOPInstanceUID','n_proyecciones','metodo','archivo','data_range','PSNR','SSIM','MAE'])
    guardar_csv(errores, args.salida / 'errores_evaluacion.csv', ['archivo', 'problema'])
    if filas:
        tabla = pd.DataFrame(filas)
        por_paciente = tabla.groupby(['PatientID', 'n_proyecciones', 'metodo'], as_index=False)[['PSNR','SSIM','MAE']].mean()
        por_paciente.to_csv(args.salida / 'metricas_por_paciente.csv', index=False)
        resumen = por_paciente.groupby(['n_proyecciones', 'metodo']).agg(
            pacientes=('PatientID','nunique'), PSNR_media=('PSNR','mean'), PSNR_sd=('PSNR','std'),
            SSIM_media=('SSIM','mean'), SSIM_sd=('SSIM','std'), MAE_media=('MAE','mean'), MAE_sd=('MAE','std')).reset_index()
        resumen.to_csv(args.salida / 'resumen_metricas_por_nivel.csv', index=False)
        print(resumen.to_string(index=False))
    print('Registros:', len(filas), 'Incidencias:', len(errores))


if __name__ == '__main__':
    main()
