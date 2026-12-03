import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

NIVELES = (10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 120, 150, 180)
UID_EJEMPLO = '1.3.6.1.4.1.14519.5.2.1.6279.6001.108189780134274361844566195422'
VERSION = '2026-12-01-v2'


def argumentos():
    p = argparse.ArgumentParser(description='Evaluacion controlada TC FBP/CS-TV/U-Net: 13 niveles, validacion, nodulos y material Canva.')
    p.add_argument('--base', default=r'.')
    p.add_argument('--modo', choices=['piloto', 'completo'], default='completo')
    p.add_argument('--escala-cs', type=float, default=0.5)
    p.add_argument('--escala-dl', type=float, default=0.5)
    p.add_argument('--tam-roi', type=int, default=112)
    p.add_argument('--rango-vista', type=float, default=0.75)
    p.add_argument('--max-cortes', type=int, default=0)
    p.add_argument('--recalcular', action='store_true')
    p.add_argument('--salida', default='EVALUACION_FINAL_CONTROLADA')
    return p.parse_args()


def guardar_json(ruta, datos):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding='utf-8')


def uid_hash(uid):
    return hashlib.sha256(uid.encode('utf-8')).hexdigest()[:16]


def indexar_npz(carpeta):
    if not carpeta.is_dir():
        raise FileNotFoundError(f'No existe carpeta de reconstrucciones: {carpeta}')
    grupos = defaultdict(dict)
    descartados = []
    rutas = sorted(carpeta.glob('LIDC-IDRI-*/*_n*.npz'))
    for ruta in rutas:
        try:
            with np.load(ruta, allow_pickle=False) as z:
                if not {'CS', 'DL', 'SOPInstanceUID', 'n_proyecciones'}.issubset(z.files):
                    raise ValueError('faltan claves')
                nivel = int(np.asarray(z['n_proyecciones']).item())
                if nivel not in NIVELES:
                    continue
                uid = str(np.asarray(z['SOPInstanceUID']).item())
                cs = z['CS']
                dl = z['DL']
                if cs.shape != dl.shape or cs.ndim != 2:
                    raise ValueError('dimensiones invalidas')
                clave = (ruta.parent.name, uid)
                if nivel in grupos[clave]:
                    raise ValueError('nivel duplicado')
                grupos[clave][nivel] = ruta
        except Exception as exc:
            descartados.append({'archivo': str(ruta), 'error': str(exc)})
    completos = {k: v for k, v in grupos.items() if set(v) == set(NIVELES)}
    incompletos = [{'paciente': k[0], 'uid': k[1], 'faltantes': sorted(set(NIVELES) - set(v))} for k, v in grupos.items() if set(v) != set(NIVELES)]
    return completos, descartados, incompletos, len(rutas)


def leer_dataset(base):
    raiz = base / 'resultados_proyecto'
    for nombre in ('dataset_experimental.csv', 'dataset_completo.csv'):
        ruta = raiz / nombre
        if not ruta.is_file():
            continue
        tabla = pd.read_csv(ruta, dtype=str, low_memory=False, usecols=lambda c: c in ('SOPInstanceUID', 'archivo', 'PatientID', 'particion'))
        if {'SOPInstanceUID', 'archivo'}.issubset(tabla.columns):
            return tabla, ruta
    raise FileNotFoundError('No se encontro dataset_experimental.csv con SOPInstanceUID y archivo.')


def resolver_dicom(base, ruta_texto):
    valor = str(ruta_texto).strip().strip('"').strip("'")
    if not valor or valor.lower() in {'nan', 'none'}:
        return None
    p = Path(valor)
    candidatos = [p, base / p, base / 'resultados_proyecto' / p, base / 'data' / p, base / 'lidc_idri' / p, base / 'LIDC-IDRI new' / p]
    for candidato in candidatos:
        if candidato.is_file():
            return candidato
    return None


def mapa_dicoms(base, tabla):
    mapa = defaultdict(list)
    for uid, archivo in zip(tabla['SOPInstanceUID'].fillna(''), tabla['archivo'].fillna('')):
        if uid and archivo:
            mapa[str(uid)].append(str(archivo))
    return mapa


def leer_referencia(base, mapa, paciente, uid, forma):
    if uid not in mapa:
        raise FileNotFoundError(f'Sin ruta DICOM para UID {uid}')
    ruta = None
    for texto in mapa[uid]:
        ruta = resolver_dicom(base, texto)
        if ruta is not None:
            break
    if ruta is None:
        raise FileNotFoundError(f'El DICOM de {paciente} / {uid} no existe en las rutas del dataset')
    d = pydicom.dcmread(str(ruta))
    if str(getattr(d, 'SOPInstanceUID', '')) != uid:
        raise ValueError('El SOPInstanceUID del archivo DICOM no coincide con el NPZ')
    if str(getattr(d, 'Modality', '')) != 'CT':
        raise ValueError('El archivo DICOM no es TC')
    pix = d.pixel_array.astype(np.float32)
    hu = pix * float(getattr(d, 'RescaleSlope', 1.0)) + float(getattr(d, 'RescaleIntercept', 0.0))
    ref = (np.clip(hu, -1000.0, 1000.0) + 1000.0) / 2000.0
    if ref.shape != forma:
        raise ValueError(f'Dimensiones DICOM {ref.shape} incompatibles con NPZ {forma}')
    if not np.isfinite(ref).all():
        raise ValueError('Referencia no finita')
    return ref.astype(np.float32), hu.astype(np.float32), ruta


def leer_anotaciones(raiz):
    ruta = raiz / 'analisis_nodulos' / 'anotaciones_en_cortes.csv'
    if not ruta.is_file():
        return pd.DataFrame(columns=['SOPInstanceUID', 'centro_x_px', 'centro_y_px']), ruta
    df = pd.read_csv(ruta, dtype={'SOPInstanceUID': str, 'PatientID': str}, low_memory=False)
    exigidas = {'SOPInstanceUID', 'centro_x_px', 'centro_y_px'}
    if not exigidas.issubset(df.columns):
        raise ValueError(f'Faltan columnas en {ruta}: {sorted(exigidas - set(df.columns))}')
    df['centro_x_px'] = pd.to_numeric(df['centro_x_px'], errors='coerce')
    df['centro_y_px'] = pd.to_numeric(df['centro_y_px'], errors='coerce')
    df = df.dropna(subset=['SOPInstanceUID', 'centro_x_px', 'centro_y_px']).copy()
    return df, ruta


def agrupar_anotaciones(df, uid, forma, tam, tolerancia=12.0):
    if df.empty:
        return []
    filas = df.loc[df['SOPInstanceUID'] == uid].copy()
    if filas.empty:
        return []
    orden = ['n_puntos_contorno'] if 'n_puntos_contorno' in filas.columns else []
    if orden:
        filas['n_puntos_contorno'] = pd.to_numeric(filas['n_puntos_contorno'], errors='coerce').fillna(0)
        filas = filas.sort_values('n_puntos_contorno', ascending=False)
    grupos = []
    h, w = forma
    for _, fila in filas.iterrows():
        x = float(fila['centro_x_px'])
        y = float(fila['centro_y_px'])
        if not (0 <= x < w and 0 <= y < h):
            continue
        incluido = False
        for grupo in grupos:
            media = np.median(np.asarray(grupo['puntos']), axis=0)
            if float(np.hypot(x - media[0], y - media[1])) <= tolerancia:
                grupo['puntos'].append((x, y))
                if 'lector_xml' in filas.columns:
                    grupo['lectores'].add(str(fila.get('lector_xml', '')))
                incluido = True
                break
        if not incluido:
            grupos.append({'puntos': [(x, y)], 'lectores': {str(fila.get('lector_xml', ''))} if 'lector_xml' in filas.columns else set()})
    rois = []
    for grupo in grupos:
        centro = np.median(np.asarray(grupo['puntos']), axis=0)
        x, y = float(centro[0]), float(centro[1])
        sx = min(tam, w)
        sy = min(tam, h)
        x0 = max(0, min(int(round(x)) - sx // 2, w - sx))
        y0 = max(0, min(int(round(y)) - sy // 2, h - sy))
        rois.append({'x0': x0, 'y0': y0, 'x1': x0 + sx, 'y1': y0 + sy,
                     'centro_x': x, 'centro_y': y, 'anotaciones_agrupadas': len(grupo['puntos']),
                     'lectores_distintos': len(grupo['lectores'])})
    rois.sort(key=lambda r: (-r['lectores_distintos'], -r['anotaciones_agrupadas'], r['centro_y'], r['centro_x']))
    for i, roi in enumerate(rois, 1):
        roi['id_roi'] = f'ROI_{i:02d}'
    return rois


def recortar(im, roi):
    return im[roi['y0']:roi['y1'], roi['x0']:roi['x1']]


def fbp_astra(ref, nivel, astra):
    if ref.ndim != 2 or ref.shape[0] != ref.shape[1]:
        raise ValueError('FBP ASTRA requiere imagen cuadrada')
    n = ref.shape[0]
    det = int(math.ceil(math.sqrt(2.0) * n))
    angulos = np.linspace(0, np.pi, int(nivel), endpoint=False).astype(np.float32)
    pg = astra.create_proj_geom('parallel', 1.0, det, angulos)
    vg = astra.create_vol_geom(n, n)
    pid = sid = rid = aid = None
    try:
        pid = astra.create_projector('line', pg, vg)
        sid, sino = astra.create_sino(np.ascontiguousarray(ref, dtype=np.float32), pid)
        if sino.shape != (nivel, det):
            raise ValueError(f'Sinograma ASTRA inesperado: {sino.shape}')
        rid = astra.data2d.create('-vol', vg)
        cfg = astra.astra_dict('FBP')
        cfg['ProjectorId'] = pid
        cfg['ProjectionDataId'] = sid
        cfg['ReconstructionDataId'] = rid
        cfg['option'] = {'FilterType': 'ram-lak'}
        aid = astra.algorithm.create(cfg)
        astra.algorithm.run(aid)
        out = np.asarray(astra.data2d.get(rid), dtype=np.float32).copy()
    finally:
        if aid is not None:
            astra.algorithm.delete(aid)
        if rid is not None:
            astra.data2d.delete(rid)
        if sid is not None:
            astra.data2d.delete(sid)
        if pid is not None:
            astra.projector.delete(pid)
    if out.shape != ref.shape or not np.isfinite(out).all():
        raise ValueError(f'FBP no valido en {nivel} proyecciones')
    return out


def metricas(ref, x):
    ref64 = np.asarray(ref, dtype=np.float64)
    x64 = np.asarray(x, dtype=np.float64)
    if ref64.shape != x64.shape:
        raise ValueError('Diferente forma para PSNR/SSIM')
    if min(ref64.shape) < 7:
        raise ValueError('ROI demasiado pequeña para SSIM')
    if not np.isfinite(x64).all():
        raise ValueError('Reconstruccion contiene valores no finitos')
    d = ref64 - x64
    return {'PSNR_dB': float(peak_signal_noise_ratio(ref64, x64, data_range=1.0)),
            'SSIM': float(structural_similarity(ref64, x64, data_range=1.0)),
            'MAE': float(np.mean(np.abs(d))),
            'RMSE': float(np.sqrt(np.mean(d * d)))}


def estadisticas_intensidad(im):
    return {'min': float(np.min(im)), 'max': float(np.max(im)),
            'media': float(np.mean(im)), 'p01': float(np.percentile(im, 1)),
            'p99': float(np.percentile(im, 99)),
            'pct_fuera_0_1': 100.0 * float(np.mean((im < 0) | (im > 1)))}


def leer_caso(rutas):
    data = {}
    forma = None
    for n in NIVELES:
        with np.load(rutas[n], allow_pickle=False) as z:
            cs = np.asarray(z['CS'], dtype=np.float32)
            dl = np.asarray(z['DL'], dtype=np.float32)
        if cs.shape != dl.shape or cs.ndim != 2:
            raise ValueError(f'Dimensiones incorrectas en {n} proyecciones')
        if forma is None:
            forma = cs.shape
        if cs.shape != forma:
            raise ValueError('NPZ de distintos niveles no tienen las mismas dimensiones')
        if not np.isfinite(cs).all() or not np.isfinite(dl).all():
            raise ValueError('NPZ con valores no finitos')
        data[n] = {'CS-TV': cs, 'U-Net': dl}
    return data, forma


def procesar_caso(base, dicoms, anotaciones, clave, rutas, astra, escala_cs, escala_dl, tam_roi):
    paciente, uid = clave
    raw, forma = leer_caso(rutas)
    ref, hu, dicom = leer_referencia(base, dicoms, paciente, uid, forma)
    rois = agrupar_anotaciones(anotaciones, uid, forma, tam_roi)
    globales = []
    locales = []
    intensidades = []
    imagenes = {}
    for n in NIVELES:
        fbp = fbp_astra(ref, n, astra)
        cs_raw = raw[n]['CS-TV']
        dl_raw = raw[n]['U-Net']
        comparaciones = {
            'FBP': fbp,
            'CS-TV_crudo': cs_raw,
            'U-Net_crudo': dl_raw,
            'CS-TV_escala_fija': cs_raw * escala_cs,
            'U-Net_escala_fija': dl_raw * escala_dl,
        }
        imagenes[n] = {'FBP': fbp, 'CS-TV': comparaciones['CS-TV_escala_fija'], 'U-Net': comparaciones['U-Net_escala_fija']}
        for metodo, im in comparaciones.items():
            datos = {'PatientID': paciente, 'SOPInstanceUID': uid, 'proyecciones': n, 'metodo': metodo}
            globales.append({**datos, **metricas(ref, im)})
            intensidades.append({**datos, **estadisticas_intensidad(im)})
            for roi in rois:
                locales.append({**datos, 'id_roi': roi['id_roi'], 'centro_x': roi['centro_x'],
                                'centro_y': roi['centro_y'], 'anotaciones_agrupadas': roi['anotaciones_agrupadas'],
                                'lectores_distintos': roi['lectores_distintos'],
                                **metricas(recortar(ref, roi), recortar(im, roi))})
    return {
        'global': pd.DataFrame(globales), 'roi': pd.DataFrame(locales),
        'intensidades': pd.DataFrame(intensidades),
        'ref': ref, 'hu': hu, 'imagenes': imagenes, 'rois': rois, 'dicom': str(dicom)
    }


def guardar_caso(directorio, clave, resultado, ajustes):
    paciente, uid = clave
    nombre = f'{paciente}_{uid_hash(uid)}'
    p = directorio / nombre
    p.mkdir(parents=True, exist_ok=True)
    resultado['global'].to_csv(p / 'metricas_globales.csv', index=False)
    resultado['roi'].to_csv(p / 'metricas_roi.csv', index=False)
    resultado['intensidades'].to_csv(p / 'intensidades.csv', index=False)
    guardar_json(p / 'metadata.json', {'version': VERSION, 'PatientID': paciente, 'SOPInstanceUID': uid,
                                       'DICOM': resultado['dicom'], 'n_rois': len(resultado['rois']),
                                       'rois': resultado['rois'], 'ajustes': ajustes, 'completo': True})
    return p


def guardar_png(im, ruta, vmax=0.75):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(im, 0.0, vmax) / vmax
    Image.fromarray(np.rint(x * 255).astype(np.uint8), mode='L').save(ruta)


def fuente(tam):
    alternativas = [Path(r'C:\Windows\Fonts\arial.ttf'), Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]
    for ruta in alternativas:
        if ruta.is_file():
            return ImageFont.truetype(str(ruta), tam)
    return ImageFont.load_default()


def montaje(ruta, imagenes, vmax, titulo):
    w, h = 360, 435
    columnas = 4
    filas = math.ceil(len(imagenes) / columnas)
    lienzo = Image.new('RGB', (columnas * w, filas * h + 65), 'white')
    d = ImageDraw.Draw(lienzo)
    d.text((24, 16), titulo, fill='#10203e', font=fuente(30))
    for i, (nombre, img) in enumerate(imagenes):
        y, x = divmod(i, columnas)
        im = Image.fromarray(np.rint(np.clip(img, 0, vmax) / vmax * 255).astype(np.uint8), mode='L').convert('RGB')
        im.thumbnail((330, 305))
        lienzo.paste(im, (x * w + 15, y * h + 105))
        d.text((x * w + 20, y * h + 75), nombre, fill='#10203e', font=fuente(20))
    lienzo.save(ruta)


def gif_comparacion(ruta, ref, imagenes, metodo, vmax):
    frames = []
    for n in NIVELES:
        lienzo = Image.new('RGB', (930, 510), 'white')
        d = ImageDraw.Draw(lienzo)
        d.text((25, 20), 'Referencia', fill='#10203e', font=fuente(24))
        d.text((495, 20), f'{metodo} · {n} proyecciones', fill='#10203e', font=fuente(24))
        for i, im in enumerate((ref, imagenes[n][metodo])):
            g = Image.fromarray(np.rint(np.clip(im, 0, vmax) / vmax * 255).astype(np.uint8), mode='L').convert('RGB')
            g = g.resize((445, 445), Image.Resampling.LANCZOS)
            lienzo.paste(g, (10 + i * 470, 60))
        frames.append(np.asarray(lienzo))
    imageio.mimsave(ruta, frames, duration=0.65, loop=0)


def exportar_figuras(base_salida, clave, resultado, vmax, nombre, escala_cs, escala_dl):
    paciente, uid = clave
    out = base_salida / nombre
    out.mkdir(parents=True, exist_ok=True)
    ref, hu, imagenes = resultado['ref'], resultado['hu'], resultado['imagenes']
    guardar_png(ref, out / 'Referencia_normalizada.png', vmax)
    guardar_png((hu - (-1350.0)) / 3000.0, out / 'HU_visualizacion_amplia.png', 1.0)
    guardar_png((hu - (-1350.0)) / 1500.0, out / 'Ventana_pulmonar_WC_-600_WW_1500.png', 1.0)
    for metodo in ('FBP', 'CS-TV', 'U-Net'):
        folder = out / metodo.replace('-', '_')
        folder.mkdir(exist_ok=True)
        for n in NIVELES:
            guardar_png(imagenes[n][metodo], folder / f'{metodo.replace("-", "_")}_{n:03d}.png', vmax)
        montaje(out / f'Montaje_{metodo.replace("-", "_")}_13_niveles.png',
                [('Referencia', ref)] + [(f'{n} proyecciones', imagenes[n][metodo]) for n in NIVELES],
                vmax, f'{metodo} · {paciente} · 13 niveles')
        montaje(out / f'Montaje_{metodo.replace("-", "_")}_10_90_180.png',
                [('Referencia', ref)] + [(f'{n} proyecciones', imagenes[n][metodo]) for n in (10, 90, 180)],
                vmax, f'{metodo} · {paciente}')
        gif_comparacion(out / f'GIF_{metodo.replace("-", "_")}_13_niveles.gif', ref, imagenes, metodo, vmax)
    for roi in resultado['rois'][:3]:
        rdir = out / 'NODULOS' / roi['id_roi']
        rdir.mkdir(parents=True, exist_ok=True)
        rec = recortar(ref, roi)
        guardar_png(rec, rdir / 'Referencia_ROI.png', vmax)
        for metodo in ('FBP', 'CS-TV', 'U-Net'):
            r_imgs = {n: {metodo: recortar(imagenes[n][metodo], roi)} for n in NIVELES}
            for n in NIVELES:
                guardar_png(r_imgs[n][metodo], rdir / f'{metodo.replace("-", "_")}_{n:03d}_ROI.png', vmax)
            montaje(rdir / f'Montaje_ROI_{metodo.replace("-", "_")}.png',
                    [('Referencia', rec)] + [(f'{n} proyecciones', r_imgs[n][metodo]) for n in NIVELES],
                    vmax, f'Nodulo anotado · {metodo}')
            gif_comparacion(rdir / f'GIF_ROI_{metodo.replace("-", "_")}.gif', rec, r_imgs, metodo, vmax)
    guardar_json(out / 'procedencia.json', {'version': VERSION, 'PatientID': paciente, 'SOPInstanceUID': uid,
                                          'DICOM': resultado['dicom'], 'rois': resultado['rois'],
                                          'factor_CS': escala_cs, 'factor_DL': escala_dl,
                                          'aclaracion': 'Las imagenes CS y DL muestran la hipotesis fija de escala; no se debe considerar validada sin confirmar origen de preprocesamiento.'})
    return out


def consolidar(carpeta_casos, carpeta_reportes, ajustes):
    carpetas = sorted(x for x in carpeta_casos.iterdir() if x.is_dir() and (x / 'metadata.json').is_file())
    globales, locales, intensidades = [], [], []
    errores = []
    for p in carpetas:
        try:
            meta = json.loads((p / 'metadata.json').read_text(encoding='utf-8'))
            if meta.get('version') != VERSION or meta.get('ajustes') != ajustes or not meta.get('completo'):
                continue
            globales.append(pd.read_csv(p / 'metricas_globales.csv'))
            intensidades.append(pd.read_csv(p / 'intensidades.csv'))
            pr = p / 'metricas_roi.csv'
            if pr.is_file() and pr.stat().st_size > 3:
                aux = pd.read_csv(pr)
                if not aux.empty:
                    locales.append(aux)
        except Exception as exc:
            errores.append(f'{p.name}: {exc}')
    carpeta_reportes.mkdir(parents=True, exist_ok=True)
    if not globales:
        return {'casos': 0, 'pacientes': 0, 'rois': 0, 'errores': errores}
    dg = pd.concat(globales, ignore_index=True)
    dg.to_csv(carpeta_reportes / 'METRICAS_TODOS_LOS_CORTES.csv', index=False)
    di = pd.concat(intensidades, ignore_index=True)
    di.to_csv(carpeta_reportes / 'AUDITORIA_INTENSIDADES.csv', index=False)
    if locales:
        dr = pd.concat(locales, ignore_index=True)
        dr.to_csv(carpeta_reportes / 'METRICAS_TODAS_LAS_ROI.csv', index=False)
    else:
        dr = pd.DataFrame()
        (carpeta_reportes / 'SIN_ROI_DISPONIBLES.txt').write_text('No se encontraron ROI con anotaciones para los cortes procesados.', encoding='utf-8')
    resumenes = {}
    for categoria, df in [('global', dg), ('ROI', dr)]:
        if df.empty:
            continue
        agrupado = df.groupby(['PatientID', 'proyecciones', 'metodo'], as_index=False)[['PSNR_dB', 'SSIM', 'MAE', 'RMSE']].mean()
        agrupado.to_csv(carpeta_reportes / f'METRICAS_POR_PACIENTE_{categoria}.csv', index=False)
        resumen = agrupado.groupby(['proyecciones', 'metodo'], as_index=False).agg(
            pacientes=('PatientID', 'nunique'),
            PSNR_media=('PSNR_dB', 'mean'), PSNR_std=('PSNR_dB', 'std'),
            SSIM_media=('SSIM', 'mean'), SSIM_std=('SSIM', 'std'),
            MAE_media=('MAE', 'mean'), MAE_std=('MAE', 'std'),
            RMSE_media=('RMSE', 'mean'), RMSE_std=('RMSE', 'std'))
        resumen.to_csv(carpeta_reportes / f'RESUMEN_POR_PROYECCIONES_{categoria}.csv', index=False)
        resumenes[categoria] = resumen
        ganadores = []
        disponibles = resumen[resumen['metodo'].isin(['FBP', 'CS-TV_escala_fija', 'U-Net_escala_fija'])]
        for nivel in NIVELES:
            m = disponibles[disponibles['proyecciones'] == nivel]
            if len(m) != 3:
                continue
            for metrica, columna, orden_desc in [('PSNR', 'PSNR_media', False), ('SSIM', 'SSIM_media', False), ('MAE', 'MAE_media', True)]:
                mejor = m.sort_values(columna, ascending=orden_desc).iloc[0]
                ganadores.append({'proyecciones': nivel, 'metrica': metrica, 'mejor_metodo_descriptivo': mejor['metodo'],
                                  'valor_medio': float(mejor[columna]), 'pacientes': int(mejor['pacientes']),
                                  'estado': 'PROVISIONAL: confirmar normalizacion en fuente de CS/U-Net'})
        pd.DataFrame(ganadores).to_csv(carpeta_reportes / f'MEJOR_METODO_DESCRIPTIVO_{categoria}.csv', index=False)
        diferencias = []
        pares = [('CS-TV_escala_fija', 'FBP'), ('U-Net_escala_fija', 'FBP'), ('CS-TV_escala_fija', 'U-Net_escala_fija')]
        for n in NIVELES:
            corte = agrupado[agrupado['proyecciones'] == n]
            for a, b in pares:
                x = corte[corte['metodo'] == a].set_index('PatientID')
                y = corte[corte['metodo'] == b].set_index('PatientID')
                comunes = sorted(set(x.index).intersection(y.index))
                if not comunes:
                    continue
                for metrica in ('PSNR_dB', 'SSIM', 'MAE'):
                    dif = (x.loc[comunes, metrica] - y.loc[comunes, metrica]).to_numpy(dtype=float)
                    rng = np.random.default_rng(126)
                    if len(comunes) >= 2:
                        muestras = rng.choice(dif, size=(2000, len(dif)), replace=True).mean(axis=1)
                        low, high = np.percentile(muestras, [2.5, 97.5])
                    else:
                        low, high = np.nan, np.nan
                    diferencias.append({'proyecciones': n, 'metrica': metrica, 'metodo_A': a, 'metodo_B': b,
                                        'n_pacientes_pareados': len(comunes), 'diferencia_media_A_menos_B': np.mean(dif),
                                        'IC95_bootstrap_inferior': low, 'IC95_bootstrap_superior': high})
        pd.DataFrame(diferencias).to_csv(carpeta_reportes / f'COMPARACIONES_PAREADAS_{categoria}.csv', index=False)
        for metrica in ('PSNR', 'SSIM', 'MAE'):
            campo = {'PSNR': 'PSNR_media', 'SSIM': 'SSIM_media', 'MAE': 'MAE_media'}[metrica]
            fig, ax = plt.subplots(figsize=(9.5, 5.0))
            for method in ('FBP', 'CS-TV_escala_fija', 'U-Net_escala_fija'):
                sel = resumen[resumen['metodo'] == method].sort_values('proyecciones')
                if not sel.empty:
                    ax.plot(sel['proyecciones'], sel[campo], marker='o', label=method)
            ax.set_xlabel('Número de proyecciones')
            ax.set_ylabel(metrica)
            ax.grid(alpha=0.3)
            ax.legend()
            ax.set_title(f'{metrica} · {categoria} · promedio por paciente')
            fig.tight_layout()
            fig.savefig(carpeta_reportes / f'GRAFICO_{categoria}_{metrica}.png', dpi=180)
            plt.close(fig)
    conteos = {'casos': int(dg[['PatientID', 'SOPInstanceUID']].drop_duplicates().shape[0]),
               'pacientes': int(dg['PatientID'].nunique()),
               'rois': int(dr[['PatientID', 'SOPInstanceUID', 'id_roi']].drop_duplicates().shape[0]) if not dr.empty else 0,
               'anotaciones': 'Coordenadas de centros, ROI cuadrada; no segmentacion de nodulo',
               'escalas': 'crudo y factor fijo',
               'validacion_escala': 'PENDIENTE DE CONFIRMAR EN EL CODIGO ORIGINAL',
               'filtro_FBP': 'ASTRA CPU, line, Ram-Lak, geometria paralela, ceil(sqrt(2)*N) detectores',
               'errores': errores}
    guardar_json(carpeta_reportes / 'RESUMEN_METODOLOGICO.json', conteos)
    return conteos


def main():
    args = argumentos()
    if args.tam_roi < 7:
        raise ValueError('El tamaño de ROI debe ser de al menos 7 pixeles')
    if not (args.rango_vista > 0 and args.escala_cs > 0 and args.escala_dl > 0):
        raise ValueError('Los factores y el rango de visualizacion deben ser positivos')
    try:
        import astra
    except ImportError as exc:
        raise RuntimeError('No está instalado ASTRA en este entorno. No se usará scikit-image como sustituto. Revisa el entorno virtual de VS Code.') from exc
    base = Path(args.base)
    raiz = base / 'resultados_proyecto'
    destino = raiz / 'figuras_presentacion' / args.salida
    casos_dir = destino / 'CASOS_EVALUADOS'
    rep_dir = destino / 'REPORTES'
    figs_dir = destino / 'FIGURAS_CANVA'
    casos_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)
    ajustes = {'version': VERSION, 'escala_cs': args.escala_cs, 'escala_dl': args.escala_dl,
               'tam_roi': args.tam_roi, 'motor_fbp': 'ASTRA_CPU_line_Ram-Lak_det_ceil(sqrt(2)*N)'}
    guardar_json(rep_dir / 'CONFIGURACION.json', {'ajustes': ajustes,
                 'advertencia': 'El factor de escala 0.5 es una hipotesis fija, no una transformacion validada en la implementacion original.',
                 'metricas': 'Todas las matrices completas sin recorte visual; data_range=1 por normalizacion de referencia.',
                 'mismos_niveles': NIVELES, 'version': VERSION})
    grupos, descartados, incompletos, total_npz = indexar_npz(raiz / 'deep_learning' / 'reconstrucciones_validacion')
    if not grupos:
        raise RuntimeError('No se encontraron cortes con 13 niveles y ambos metodos en NPZ')
    tabla, origen_tabla = leer_dataset(base)
    dicoms = mapa_dicoms(base, tabla)
    anotaciones, origen_roi = leer_anotaciones(raiz)
    anotados = set(anotaciones['SOPInstanceUID'].astype(str))
    casos = list(grupos)
    preferido = next((k for k in casos if k[1] == UID_EJEMPLO), None)
    ejemplo_roi = next((k for k in casos if k[1] in anotados and k != preferido), None)
    orden = ([preferido] if preferido else []) + ([ejemplo_roi] if ejemplo_roi else [])
    orden += sorted(k for k in casos if k not in orden)
    if args.modo == 'piloto':
        orden = orden[:2]
    if args.max_cortes > 0:
        orden = orden[:args.max_cortes]
    guardar_json(rep_dir / 'INVENTARIO.json', {'npz_encontrados': total_npz, 'cortes_completos': len(grupos),
                 'cortes_seleccionados': len(orden), 'descartados': descartados, 'incompletos': incompletos,
                 'dataset_fuente': str(origen_tabla), 'anotaciones_fuente': str(origen_roi)})
    print('Cortes completos con 13 niveles:', len(grupos), flush=True)
    print('Cortes para procesar:', len(orden), flush=True)
    print('Cortes con anotaciones disponibles:', sum(k[1] in anotados for k in grupos), flush=True)
    if not anotados:
        print('AVISO: No hay archivo de anotaciones. No se calcularán ROI.', flush=True)
    errores = []
    exportados = set()
    try:
        for indice, clave in enumerate(orden, 1):
            paciente, uid = clave
            p_case = casos_dir / f'{paciente}_{uid_hash(uid)}'
            meta = p_case / 'metadata.json'
            if meta.is_file() and not args.recalcular:
                try:
                    antiguo = json.loads(meta.read_text(encoding='utf-8'))
                    if antiguo.get('completo') and antiguo.get('version') == VERSION and antiguo.get('ajustes') == ajustes:
                        print(f'[{indice}/{len(orden)}] Ya evaluado: {paciente} {uid[-12:]}', flush=True)
                        continue
                except Exception:
                    pass
            print(f'[{indice}/{len(orden)}] Procesando {paciente} {uid[-12:]}', flush=True)
            try:
                res = procesar_caso(base, dicoms, anotaciones, clave, grupos[clave], astra, args.escala_cs, args.escala_dl, args.tam_roi)
                guardar_caso(casos_dir, clave, res, ajustes)
                if (clave == preferido or clave == ejemplo_roi) and clave not in exportados:
                    etiqueta = 'EJEMPLO_PPT' if clave == preferido else 'NODULO_ANOTADO'
                    ruta = exportar_figuras(figs_dir, clave, res, args.rango_vista, etiqueta, args.escala_cs, args.escala_dl)
                    print('Figuras del caso:', ruta, flush=True)
                    exportados.add(clave)
            except Exception as exc:
                errores.append({'paciente': paciente, 'uid': uid, 'error': f'{type(exc).__name__}: {exc}'})
                print('ERROR:', type(exc).__name__, str(exc), flush=True)
                if indice <= 2 and not (p_case / 'metadata.json').exists():
                    print('Revisa los errores antes de interpretar las métricas.', flush=True)
    except KeyboardInterrupt:
        print('Interrupción solicitada. Consolidando los cortes terminados.', flush=True)
    resumen = consolidar(casos_dir, rep_dir, ajustes)
    guardar_json(rep_dir / 'ERRORES_PROCESAMIENTO.json', errores)
    print('\nRESULTADO:', resumen, flush=True)
    print('CARPETA:', destino, flush=True)
    if resumen['casos'] == 0:
        raise RuntimeError('No se completó ningún corte. Revisa ERRORES_PROCESAMIENTO.json')
    print('IMPORTANTE: La escala fija es una hipótesis técnica, pendiente de confirmar en el código que generó los NPZ.', flush=True)


if __name__ == '__main__':
    main()
