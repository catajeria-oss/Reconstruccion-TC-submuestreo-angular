import argparse
import hashlib
import importlib.util
import json
import os
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

NIVELES_ORIGINALES = (10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 120, 150, 180)
NIVELES_EXTENDIDOS = (240, 360, 540, 720, 900)
VERSION = '2026-12-02-unet-solo-inferencia-v1'


def opciones():
    p = argparse.ArgumentParser(description='Completar U-Net sin recalcular ni modificar FBP y CS-TV')
    p.add_argument('--base', type=Path, default=Path(r'.'))
    p.add_argument('--casos', type=Path, default=None)
    p.add_argument('--adaptador', type=Path, default=None)
    p.add_argument('--salida', type=Path, default=None)
    p.add_argument('--control', type=Path, default=None)
    p.add_argument('--modo', choices=('piloto', 'completar', 'resumen'), default='piloto')
    p.add_argument('--niveles', choices=('originales', 'extendidos', 'todos'), default='todos')
    p.add_argument('--permitir-extrapolacion', action='store_true')
    p.add_argument('--recalcular-dl', action='store_true')
    p.add_argument('--max-pacientes', type=int, default=0)
    return p.parse_args()


def guardar_json(ruta, contenido):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(contenido, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def descubrir_casos(carpeta):
    casos = []
    if not carpeta.is_dir():
        raise FileNotFoundError(f'No existe la carpeta de resultados: {carpeta}')
    for directorio in sorted(carpeta.glob('LIDC-IDRI-*')):
        if not directorio.is_dir():
            continue
        archivos = sorted(directorio.glob('n*.npz'))
        meta_path = directorio / 'PROCEDENCIA.json'
        if not meta_path.is_file():
            raise RuntimeError(f'Falta PROCEDENCIA.json en {directorio}')
        meta = json.loads(meta_path.read_text(encoding='utf-8-sig'))
        if archivos:
            casos.append((directorio, archivos, meta))
    if not casos:
        raise RuntimeError('No se encontraron casos con NPZ guardados')
    return casos


def cargar_adaptador(ruta):
    if not ruta.is_file():
        raise FileNotFoundError(f'No encuentro el adaptador de U-Net: {ruta}')
    spec = importlib.util.spec_from_file_location('unet_adaptador_original_tc', str(ruta.resolve()))
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    if not callable(getattr(modulo, 'inferir', None)):
        raise ValueError('El adaptador no tiene inferir(fbp, numero_proyecciones)')
    return modulo


def revisar_control(path):
    if path is None or not path.is_file():
        return {'estado': 'no_se_proporciono_control', 'aprobado': False, 'observacion': 'Las inferencias se consideran exploratorias'}
    obj = json.loads(path.read_text(encoding='utf-8-sig'))
    return {'estado': 'aprobado' if obj.get('valido') is True else 'no_aprobado',
            'aprobado': obj.get('valido') is True,
            'controles_independientes': obj.get('controles_independientes'),
            'mae_promedio': obj.get('mae_promedio'),
            'mae_maximo': obj.get('mae_maximo'),
            'umbral': obj.get('umbral'),
            'archivo': str(path)}


def cargar_nivel(ruta, patient, uid):
    with np.load(ruta, allow_pickle=False) as archivo:
        n = int(np.asarray(archivo['n_proyecciones']).item())
        uid_archivo = str(np.asarray(archivo['SOPInstanceUID']).item())
        if uid_archivo != uid:
            raise ValueError(f'SOPInstanceUID diferente en {ruta.name}')
        elementos = ('FBP', 'CS-TV', 'referencia')
        faltantes = set(elementos).difference(archivo.files)
        if faltantes:
            raise ValueError(f'{ruta} no contiene {sorted(faltantes)}')
        ref = np.array(archivo['referencia'], dtype=np.float32, copy=True)
        fbp = np.array(archivo['FBP'], dtype=np.float32, copy=True)
        cs = np.array(archivo['CS-TV'], dtype=np.float32, copy=True)
    for nombre, mat in [('referencia', ref), ('FBP', fbp), ('CS-TV', cs)]:
        if mat.shape != (512, 512) or not np.isfinite(mat).all():
            raise ValueError(f'{nombre}: forma o valores inválidos en {ruta}')
    return n, ref, fbp, cs


def firma_imagen(imagen):
    return hashlib.sha256(np.ascontiguousarray(imagen).tobytes()).hexdigest()


def escribir_npz_seguro(ruta, **contenido):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_name(ruta.stem + '.temporal.npz')
    np.savez_compressed(temporal, **contenido)
    os.replace(temporal, ruta)


def inferir_o_recuperar(modulo, origen, destino, patient, uid, n, ref, fbp, recalcular):
    firma = firma_imagen(fbp)
    if destino.is_file() and not recalcular:
        with np.load(destino, allow_pickle=False) as z:
            uid_prev = str(np.asarray(z['SOPInstanceUID']).item())
            n_prev = int(np.asarray(z['n_proyecciones']).item())
            firma_prev = str(np.asarray(z['firma_FBP']).item())
            if (uid_prev, n_prev, firma_prev) != (uid, n, firma):
                raise RuntimeError(f'La entrada FBP cambió desde que se generó {destino.name}; utiliza --recalcular-dl solo si corresponde')
            salida_historica = np.array(z['DL_escala_historica'], dtype=np.float32, copy=True)
            segundos = float(np.asarray(z['tiempo_inferencia_seg']).item())
        estado = 'reutilizado'
    else:
        if modulo is None:
            raise RuntimeError('Se requiere el adaptador para inferir niveles faltantes')
        inicio = time.perf_counter()
        salida_historica = np.asarray(modulo.inferir(fbp, n), dtype=np.float32)
        segundos = time.perf_counter() - inicio
        if salida_historica.shape != ref.shape or not np.isfinite(salida_historica).all():
            raise RuntimeError(f'Salida inválida de U-Net en {patient} a {n} vistas')
        escribir_npz_seguro(destino,
            DL_escala_historica=salida_historica,
            SOPInstanceUID=np.asarray(uid),
            PatientID=np.asarray(patient),
            n_proyecciones=np.int32(n),
            firma_FBP=np.asarray(firma),
            tiempo_inferencia_seg=np.float64(segundos),
            factor_para_referencia=np.float32(0.5),
            estado=np.asarray('inferencia_exploratoria'),
            rango_entrenamiento=np.asarray('10-180_vistas'),
            nivel_extrapolado=np.asarray(n > 180),
            version=np.asarray(VERSION))
        estado = 'generado'
    return salida_historica, salida_historica * np.float32(0.5), segundos, estado


def roi_de_meta(meta):
    bbox = meta.get('roi')
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError('No hay una ROI válida en PROCEDENCIA.json')
    x0, y0, x1, y1 = [int(t) for t in bbox]
    if not (0 <= x0 < x1 <= 512 and 0 <= y0 < y1 <= 512):
        raise ValueError(f'ROI fuera de la imagen: {bbox}')
    if min(x1 - x0, y1 - y0) < 7:
        raise ValueError(f'ROI demasiado pequeña: {bbox}')
    return x0, y0, x1, y1


def recortar(a, bbox):
    x0, y0, x1, y1 = bbox
    return a[y0:y1, x0:x1]


def metricas(ref, img):
    e = ref.astype(np.float64) - img.astype(np.float64)
    return {'PSNR_dB': float(peak_signal_noise_ratio(ref, img, data_range=1.0)),
            'SSIM': float(structural_similarity(ref, img, data_range=1.0)),
            'MAE': float(np.mean(np.abs(e))),
            'RMSE': float(np.sqrt(np.mean(e * e)))}


def procesar_caso(carpeta, archivos, meta, adaptador, salida, niveles, recalcular):
    patient = str(meta.get('paciente'))
    uid = str(meta.get('SOPInstanceUID'))
    bbox = roi_de_meta(meta)
    lista = []
    qc = []
    for archivo in archivos:
        n, ref, fbp, cs = cargar_nivel(archivo, patient, uid)
        if n not in niveles:
            continue
        destino = salida / 'CASOS' / carpeta.name / f'DL_n{n:04d}.npz'
        bruto, dl, segundos, estado = inferir_o_recuperar(adaptador, archivo, destino, patient, uid, n, ref, fbp, recalcular)
        metodo_a_imagen = {'FBP': fbp, 'CS-TV': cs, 'U-Net_exploratoria': dl}
        datos = {'PatientID': patient, 'SOPInstanceUID': uid,
                 'estado_particion': str(meta.get('particion', 'desconocida')),
                 'grupo_tamano_bbox': str(meta.get('grupo_tamano_bbox', 'desconocido')),
                 'id_roi': str(meta.get('id_roi', 'ROI_sin_id')),
                 'proyecciones': n, 'extrapolacion_DL': bool(n > 180),
                 'segundos_inferencia_DL': segundos,
                 'escala_DL': 'salida_historica_x_0.5_hipotesis',
                 'estado_DL': 'exploratoria_reproducibilidad_no_resuelta'}
        for metodo, img in metodo_a_imagen.items():
            for region, ar, ai in [('global', ref, img), ('ROI', recortar(ref, bbox), recortar(img, bbox))]:
                lista.append({**datos, 'metodo': metodo, 'region': region, **metricas(ar, ai)})
        qc.append({'PatientID': patient, 'SOPInstanceUID': uid, 'proyecciones': n,
                   'reutilizacion': estado, 'MAE_FBP_vs_referencia': float(np.mean(np.abs(fbp-ref))),
                   'media_DL_cruda': float(np.mean(bruto)),
                   'media_DL_evaluacion': float(np.mean(dl)),
                   'min_DL_evaluacion': float(np.min(dl)),
                   'max_DL_evaluacion': float(np.max(dl)),
                   'fraccion_DL_fuera_0_1': float(np.mean((dl < 0) | (dl > 1))),
                   'segundos_inferencia_DL': segundos,
                   'extendido_extrapolacion': bool(n > 180),
                   'origen_NPZ_FBP_CS': str(archivo),
                   'salida_NPZ_DL': str(destino)})
        print(f'  {patient} | {n:>3} vistas | DL {estado} | SSIM ROI {lista[-1]["SSIM"]:.4f}', flush=True)
    return lista, qc


def inventario(casos, niveles):
    rows = []
    for carpeta, archivos, meta in casos:
        presentes = set()
        for f in archivos:
            try:
                presentes.add(int(f.stem[1:]))
            except Exception:
                continue
        for n in niveles:
            rows.append({'PatientID': meta.get('paciente'), 'SOPInstanceUID': meta.get('SOPInstanceUID'),
                         'proyecciones': n, 'NPZ_FBP_CS_presente': n in presentes,
                         'ruta_caso': str(carpeta)})
    return pd.DataFrame(rows)


def resumir(salida):
    carpeta = salida / 'REPORTES'
    csv = carpeta / 'METRICAS_PAREADAS_18_NIVELES.csv'
    if not csv.exists():
        print('Aún no hay archivo de métricas acumuladas', flush=True)
        return
    datos = pd.read_csv(csv)
    if datos.empty:
        print('No hay métricas', flush=True)
        return
    keys = ['region', 'proyecciones', 'metodo']
    summary = datos.groupby(keys, dropna=False, as_index=False).agg(
        n_pacientes=('PatientID', 'nunique'), n_cortes=('SOPInstanceUID', 'nunique'),
        PSNR_media=('PSNR_dB', 'mean'), PSNR_sd=('PSNR_dB', 'std'),
        SSIM_media=('SSIM', 'mean'), SSIM_sd=('SSIM', 'std'),
        MAE_media=('MAE', 'mean'), MAE_sd=('MAE', 'std'))
    summary.to_csv(carpeta / 'RESUMEN_18_NIVELES_FBP_CS_DL.csv', index=False, encoding='utf-8-sig')
    for region in ('global', 'ROI'):
        tabla = summary[summary.region == region]
        if tabla.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for metodo, df in tabla.groupby('metodo'):
            df = df.sort_values('proyecciones')
            for ax, col, ylabel in zip(axes, ('PSNR_media','SSIM_media','MAE_media'), ('PSNR (dB)','SSIM','MAE')):
                ax.plot(df['proyecciones'], df[col], marker='o', markersize=4, label=metodo)
                ax.axvline(180, color='#888888', lw=.8, ls='--')
                ax.set_ylabel(ylabel)
                ax.set_xlabel('Proyecciones simuladas')
                ax.grid(alpha=.25)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(.5, -.03))
        fig.suptitle('Comparación exploratoria de las tres técnicas · ' + region)
        fig.tight_layout(rect=(0,.12,1,.93))
        fig.savefig(carpeta / f'GRAFICOS_FBP_CS_DL_{region}.png', dpi=180, bbox_inches='tight')
        plt.close(fig)
    contar = datos.groupby(['region','proyecciones','metodo'])['PatientID'].nunique().unstack('metodo', fill_value=0).reset_index()
    contar.to_csv(carpeta / 'COBERTURA_POR_NIVEL.csv', index=False, encoding='utf-8-sig')
    print(f'Reporte final: {csv} | {datos.PatientID.nunique()} pacientes | {datos.proyecciones.nunique()} niveles', flush=True)


def ejecutar(opt):
    base = opt.base
    casos_root = opt.casos or base / 'resultados_proyecto' / 'figuras_presentacion' / 'ESTUDIO_TC_FINAL_V3' / 'CASOS'
    salida = opt.salida or base / 'resultados_proyecto' / 'figuras_presentacion' / 'ESTUDIO_TC_FINAL_V3' / 'UNET_COMPLETADA'
    salida.mkdir(parents=True, exist_ok=True)
    carpeta_reportes = salida / 'REPORTES'
    carpeta_reportes.mkdir(parents=True, exist_ok=True)
    casos = descubrir_casos(casos_root)
    if opt.max_pacientes > 0:
        casos = casos[:opt.max_pacientes]
    if opt.niveles == 'originales':
        niveles = NIVELES_ORIGINALES
    elif opt.niveles == 'extendidos':
        niveles = NIVELES_EXTENDIDOS
    else:
        niveles = NIVELES_ORIGINALES + NIVELES_EXTENDIDOS
    if opt.modo == 'piloto':
        casos = casos[:1]
        niveles = tuple(n for n in (180, 240, 900) if n in niveles)
    if any(n > 180 for n in niveles) and not opt.permitir_extrapolacion and opt.modo != 'resumen':
        raise SystemExit('La U-Net no se entrenó por encima de 180 vistas: agrega --permitir-extrapolacion para procesarlas como exploratorias')
    df_inventario = inventario(casos, niveles)
    df_inventario.to_csv(carpeta_reportes / 'INVENTARIO_FBP_CS_POR_NIVEL.csv', index=False, encoding='utf-8-sig')
    if not df_inventario['NPZ_FBP_CS_presente'].all():
        faltantes = df_inventario[~df_inventario['NPZ_FBP_CS_presente']]
        raise RuntimeError('Faltan niveles de FBP/CS. Revisa INVENTARIO_FBP_CS_POR_NIVEL.csv: ' + str(len(faltantes)))
    control_archivo = opt.control
    if control_archivo is None:
        candidatos = [
            base / 'resultados_proyecto' / 'figuras_presentacion' / 'ESTUDIO_NODULOS_18_NIVELES_REV2' / 'CONTROL_REPRODUCIBILIDAD_UNET.json',
            base / 'resultados_proyecto' / 'figuras_presentacion' / 'ESTUDIO_NODULOS_18_NIVELES' / 'CONTROL_REPRODUCIBILIDAD_UNET.json',
            base / 'resultados_proyecto' / 'figuras_presentacion' / 'ESTUDIO_TC_FINAL_V3' / 'CONTROL_REPRODUCIBILIDAD_UNET.json'
        ]
        control_archivo = next((p for p in candidatos if p.is_file() and 'controles_independientes' in p.read_text(encoding='utf-8-sig')), None)
    control = revisar_control(control_archivo)
    if opt.modo == 'resumen':
        resumir(salida)
        return
    adaptador = cargar_adaptador(opt.adaptador or (Path(__file__).resolve().parent / 'adaptador_unet_factor2_diagnostico.py'))
    metadata = {'version': VERSION, 'casos_originales': str(casos_root),
                'salida_unet': str(salida), 'adaptador': str(opt.adaptador or (Path(__file__).resolve().parent / 'adaptador_unet_factor2_diagnostico.py')),
                'escala_salidas_historicas': 2.0,
                'factor_DICOM_normalizado': 0.5,
                'control_reproducibilidad': control,
                'limitacion': 'U-Net histórica no reprodujo el NPZ a 180 vistas en 3 de 20 controles; no aprobado el control completo',
                'extrapolacion_superior_180': 'Exploratoria sin entrenamiento en esos niveles',
                'referencia': 'La referencia FBP y CS-TV proviene de los NPZ existentes y nunca se modifica',
                'niveles_a_procesar': list(niveles), 'pacientes_a_procesar': len(casos)}
    guardar_json(carpeta_reportes / 'PROCEDENCIA_ESTUDIO_UNET.json', metadata)
    registros = []
    controles = []
    errores = []
    for j, (carpeta, archivos, meta) in enumerate(casos, start=1):
        print(f'Paciente {j}/{len(casos)}: {meta["paciente"]}', flush=True)
        try:
            a, b = procesar_caso(carpeta, archivos, meta, adaptador, salida, set(niveles), opt.recalcular_dl)
            registros.extend(a)
            controles.extend(b)
        except KeyboardInterrupt:
            print('Interrupción del usuario: los archivos DL guardados se conservan', flush=True)
            break
        except Exception as exc:
            errores.append({'PatientID': meta.get('paciente'), 'SOPInstanceUID': meta.get('SOPInstanceUID'),
                            'error': repr(exc), 'traceback': traceback.format_exc()[-3000:]})
            print('ERROR:', repr(exc), flush=True)
    guardar_json(carpeta_reportes / 'ERRORES_UNET.json', errores)
    if registros:
        nuevo = pd.DataFrame(registros)
        previo = carpeta_reportes / 'METRICAS_PAREADAS_18_NIVELES.csv'
        if previo.is_file():
            anterior = pd.read_csv(previo)
            nuevo = pd.concat([anterior, nuevo], ignore_index=True)
            nuevo = nuevo.drop_duplicates(['PatientID','SOPInstanceUID','proyecciones','metodo','region'], keep='last')
        nuevo.to_csv(previo, index=False, encoding='utf-8-sig')
    if controles:
        qc_path = carpeta_reportes / 'CONTROL_RANGOS_UNET.csv'
        q = pd.DataFrame(controles)
        if qc_path.exists():
            q = pd.concat([pd.read_csv(qc_path),q], ignore_index=True)
            q = q.drop_duplicates(['PatientID','SOPInstanceUID','proyecciones'], keep='last')
        q.to_csv(qc_path, index=False, encoding='utf-8-sig')
    resumir(salida)
    print('Archivos originales FBP/CS-TV intactos. Nuevas predicciones en:', salida, flush=True)


if __name__ == '__main__':
    ejecutar(opciones())
