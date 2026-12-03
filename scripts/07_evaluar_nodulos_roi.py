import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from _comun_experimentos_tc import npz_escalar, elegir_rango, calcular_metricas, clave_imagen, guardar_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resultados', type=Path, required=True)
    parser.add_argument('--roi-csv', type=Path, required=True)
    parser.add_argument('--salida', type=Path, required=True)
    parser.add_argument('--data-range', type=float)
    args = parser.parse_args()
    rois = pd.read_csv(args.roi_csv)
    requeridas = {'PatientID', 'SOPInstanceUID', 'x0', 'y0', 'x1', 'y1', 'fuente_anotacion'}
    if not requeridas.issubset(rois.columns):
        raise ValueError('Faltan columnas ROI: ' + str(sorted(requeridas.difference(rois.columns))))
    if rois.empty:
        raise ValueError('El CSV de ROI no contiene anotaciones verificadas')
    rois['SOPInstanceUID'] = rois['SOPInstanceUID'].astype(str)
    rois['PatientID'] = rois['PatientID'].astype(str)
    rois['roi_id'] = np.arange(1, len(rois) + 1)
    filas = []
    incidencias = []
    for ruta in sorted(args.resultados.rglob('*.npz')):
        try:
            with np.load(ruta, allow_pickle=False) as datos:
                sop = str(npz_escalar(datos, 'SOPInstanceUID', ''))
                if not sop:
                    continue
                paciente = str(npz_escalar(datos, 'PatientID', ''))
                if not paciente:
                    paciente = next((x for x in ruta.parts if x.startswith('LIDC-IDRI-')), '')
                rois_caso = rois[(rois['SOPInstanceUID'] == sop) & (rois['PatientID'] == paciente)]
                if rois_caso.empty:
                    continue
                ref = clave_imagen(datos, ('referencia', 'REF', 'reference'))
                if ref is None:
                    incidencias.append(dict(archivo=str(ruta), problema='Referencia ausente'))
                    continue
                rango = elegir_rango(datos, args.data_range)
                n = int(npz_escalar(datos, 'n_proyecciones'))
                for roi in rois_caso.itertuples():
                    x0, y0, x1, y1 = map(int, (roi.x0, roi.y0, roi.x1, roi.y1))
                    if not (0 <= x0 < x1 <= ref.shape[1] and 0 <= y0 < y1 <= ref.shape[0]
                            and x1 - x0 >= 7 and y1 - y0 >= 7):
                        incidencias.append(dict(archivo=str(ruta), problema=f'ROI fuera de límites: {roi.roi_id}'))
                        continue
                    ref_roi = ref[y0:y1, x0:x1]
                    for metodo in ('FBP','CS','DL'):
                        img = clave_imagen(datos, (metodo,))
                        if img is None or img.shape != ref.shape:
                            continue
                        met = calcular_metricas(ref_roi, img[y0:y1, x0:x1], rango)
                        filas.append(dict(PatientID=paciente, SOPInstanceUID=sop, n_proyecciones=n,
                                          roi_id=roi.roi_id, fuente_anotacion=roi.fuente_anotacion,
                                          metodo=metodo, PSNR_ROI=met['PSNR'], SSIM_ROI=met['SSIM'], MAE_ROI=met['MAE']))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            incidencias.append(dict(archivo=str(ruta), problema=str(exc)))
    args.salida.mkdir(parents=True, exist_ok=True)
    guardar_csv(filas, args.salida / 'metricas_roi_por_corte.csv',
                ['PatientID','SOPInstanceUID','n_proyecciones','roi_id','fuente_anotacion','metodo','PSNR_ROI','SSIM_ROI','MAE_ROI'])
    guardar_csv(incidencias, args.salida / 'incidencias_roi.csv', ['archivo', 'problema'])
    if filas:
        tabla = pd.DataFrame(filas)
        tabla.groupby(['PatientID', 'n_proyecciones', 'metodo'], as_index=False)[['PSNR_ROI','SSIM_ROI','MAE_ROI']].mean().to_csv(
            args.salida / 'metricas_roi_por_paciente.csv', index=False)
    print('Comparaciones ROI:', len(filas), 'Incidencias:', len(incidencias))


if __name__ == '__main__':
    main()
