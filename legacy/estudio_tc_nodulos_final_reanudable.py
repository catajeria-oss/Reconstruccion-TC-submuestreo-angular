import argparse
import ast
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import re
import sys
import symtable
import time
import traceback
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize
from scipy.ndimage import sobel
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ORIG = (10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 120, 150, 180)
EXTRA = (240, 360, 540, 720, 900)
VERSION = '2026-12-01-pipeline-reanudable-v3'
N = 512
DET = int(math.ceil(N * math.sqrt(2)))


def argumentos():
    p = argparse.ArgumentParser(description='Estudio independiente de nodulos y 18 niveles angulares, con procedencia y ejecucion reanudable')
    p.add_argument('--base', type=Path, default=Path(r'.'))
    p.add_argument('--modo', choices=('catalogo', 'validar-unet', 'piloto', 'ejecutar', 'analizar', 'todo', 'completar-dl'), default='catalogo')
    p.add_argument('--niveles', choices=('originales', 'extendidos', 'todos'), default='todos')
    p.add_argument('--max-pacientes', type=int, default=20)
    p.add_argument('--cortes-por-paciente', type=int, default=1)
    p.add_argument('--solo-prueba-externos', action='store_true')
    p.add_argument('--motor-cs', choices=('original', 'reserva', 'ninguno'), default='original')
    p.add_argument('--lambda-tv', type=float, default=None)
    p.add_argument('--iteraciones', type=int, default=100)
    p.add_argument('--adaptador-dl', type=str, default='')
    p.add_argument('--umbral-validacion-dl', type=float, default=0.02)
    p.add_argument('--max-galeria', type=int, default=8)
    p.add_argument('--tam-roi', type=int, default=112)
    p.add_argument('--escala-visual', type=float, default=0.75)
    p.add_argument('--escala-presentacion', choices=('crudo','factor_0.5'), default='factor_0.5')
    p.add_argument('--recalcular', action='store_true')
    p.add_argument('--solo-test', action='store_true')
    p.add_argument('--balancear-tamanos', action='store_true')
    p.add_argument('--usar-catalogo-existente', action='store_true')
    p.add_argument('--catalogo-ruta', type=Path, default=None)
    p.add_argument('--dl-exploratorio', action='store_true')
    p.add_argument('--duracion-frame-ms', type=int, default=1200)
    p.add_argument('--min-lectores', type=int, default=1)
    p.add_argument('--salida', type=str, default='ESTUDIO_TC_FINAL_V3')
    return p.parse_args()


def msg(*xs):
    print(*xs, flush=True)


def nuevo_dir(x):
    x.mkdir(parents=True, exist_ok=True)
    return x


def hash_uid(uid):
    return hashlib.sha256(str(uid).encode()).hexdigest()[:14]


def escribir_json(path, obj):
    nuevo_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding='utf-8')


def leer_csv(path):
    return pd.read_csv(path, dtype={'SOPInstanceUID': str, 'SeriesInstanceUID': str, 'PatientID': str}, low_memory=False)


def seleccionar_archivo(base, nombres):
    for n in nombres:
        ruta = base / 'resultados_proyecto' / n
        if ruta.exists():
            return ruta
    return None


def cargar_datasets(base):
    ra = base / 'resultados_proyecto'
    selpath = ra / 'dataset_experimental.csv'
    fullpath = ra / 'dataset_completo.csv'
    if not selpath.is_file():
        raise FileNotFoundError(f'Falta {selpath}')
    selected = leer_csv(selpath)
    required = {'PatientID', 'SeriesInstanceUID', 'SOPInstanceUID', 'archivo', 'particion'}
    if not required.issubset(selected.columns):
        raise ValueError(f'Faltan columnas dataset experimental: {required - set(selected.columns)}')
    selected = selected.drop_duplicates('SOPInstanceUID')
    allrows = leer_csv(fullpath) if fullpath.is_file() else selected.copy()
    if not {'PatientID', 'SeriesInstanceUID', 'SOPInstanceUID', 'archivo'}.issubset(allrows.columns):
        raise ValueError('dataset_completo.csv no contiene todas las columnas requeridas')
    allrows = allrows.drop_duplicates('SOPInstanceUID').copy()
    allrows['SOPInstanceUID'] = allrows['SOPInstanceUID'].astype(str)
    allrows['SeriesInstanceUID'] = allrows['SeriesInstanceUID'].astype(str)
    allrows['PatientID'] = allrows['PatientID'].astype(str)
    return selected, allrows, ('completo' if fullpath.is_file() else 'experimental')


def grupo_particion(selected):
    train = set()
    val = set()
    test = set()
    for patient, g in selected.groupby('PatientID'):
        cats = set(str(s).lower().strip() for s in g['particion'].dropna())
        if cats & {'train', 'training', 'entrenamiento'}:
            train.add(str(patient))
        elif cats & {'test', 'testing', 'prueba'}:
            test.add(str(patient))
        elif cats & {'validation', 'validacion', 'val'}:
            val.add(str(patient))
    return train, val, test


def quitar_ns(root):
    for item in root.iter():
        if isinstance(item.tag, str):
            item.tag = item.tag.rsplit('}', 1)[-1]
    return root


def tnode(node, path):
    if node is None:
        return ''
    el = node.find(path)
    return str(el.text).strip() if el is not None and el.text is not None else ''


def localizar_xml(base):
    paths = [base / 'data' / 'LIDC-XML-only.zip', base / 'LIDC-IDRI new' / 'LIDC-XML-only.zip', base / 'LIDC-XML-only.zip']
    for p in paths:
        if p.is_file():
            return p
    raise FileNotFoundError('Falta LIDC-XML-only.zip en data/ o en la carpeta LIDC-IDRI new')


def anotar_xml(base, allrows, out):
    xml = localizar_xml(base)
    m = allrows.set_index('SOPInstanceUID', drop=False)
    series_allowed = set(allrows['SeriesInstanceUID'].astype(str))
    anot = []
    stats = {'zip': str(xml), 'xml_totales': 0, 'xml_series_encontradas': 0, 'anotaciones_sop': 0}
    with zipfile.ZipFile(xml) as z:
        for filename in z.namelist():
            if not filename.lower().endswith('.xml'):
                continue
            stats['xml_totales'] += 1
            try:
                root = quitar_ns(ET.fromstring(z.read(filename)))
                header = root.find('ResponseHeader')
                serie = tnode(header, 'SeriesInstanceUid') or tnode(header, 'SeriesInstanceUID')
                if serie not in series_allowed:
                    continue
                stats['xml_series_encontradas'] += 1
                for lid, session in enumerate(root.findall('readingSession'), start=1):
                    for nd in session.findall('unblindedReadNodule'):
                        if nd.find('characteristics') is None:
                            continue
                        nid = tnode(nd, 'noduleID')
                        for r in nd.findall('roi'):
                            if tnode(r, 'inclusion').upper() == 'FALSE':
                                continue
                            sop = tnode(r, 'imageSOP_UID')
                            if not sop or sop not in m.index:
                                continue
                            record = m.loc[sop]
                            if isinstance(record, pd.DataFrame):
                                record = record.iloc[0]
                            if str(record['SeriesInstanceUID']) != serie:
                                continue
                            pts = []
                            for edge in r.findall('edgeMap'):
                                try:
                                    pts.append((int(tnode(edge, 'xCoord')), int(tnode(edge, 'yCoord'))))
                                except ValueError:
                                    pass
                            if len(pts) < 3:
                                continue
                            xy = np.asarray(pts)
                            xx, yy = xy[:, 0], xy[:, 1]
                            psx = pd.to_numeric(record.get('PixelSpacing_2', np.nan), errors='coerce')
                            psy = pd.to_numeric(record.get('PixelSpacing_1', np.nan), errors='coerce')
                            diam = max((xx.max() - xx.min()) * psx, (yy.max() - yy.min()) * psy) if np.isfinite(psx) and np.isfinite(psy) else float('nan')
                            anot.append({'PatientID': str(record['PatientID']), 'SeriesInstanceUID': serie,
                                         'SOPInstanceUID': sop, 'archivo': str(record['archivo']),
                                         'lector': lid, 'id_del_lector': nid, 'centro_x_px': float(np.mean(xx)),
                                         'centro_y_px': float(np.mean(yy)), 'diametro_bbox_mm': float(diam),
                                         'ancho_bbox_px': int(xx.max() - xx.min()), 'alto_bbox_px': int(yy.max() - yy.min()),
                                         'n_puntos': len(pts), 'xml': filename})
                            stats['anotaciones_sop'] += 1
            except (ET.ParseError, UnicodeError, KeyError, ValueError):
                continue
    df = pd.DataFrame(anot)
    if df.empty:
        raise RuntimeError('No se emparejó ningún nódulo XML con SOP del catálogo. Revisa dataset_completo.csv y ZIP XML.')
    df.to_csv(out / 'ANOTACIONES_XML_POR_LECTOR.csv', index=False)
    escribir_json(out / 'ESTADISTICAS_CATALOGO_XML.json', stats)
    return df


def cargar_anotaciones(base, allrows, out, rebuild=False):
    path = out / 'ANOTACIONES_XML_POR_LECTOR.csv'
    if path.is_file() and not rebuild:
        return leer_csv(path), str(path)
    try:
        df = anotar_xml(base, allrows, out)
        return df, str(path)
    except FileNotFoundError:
        prev = base / 'resultados_proyecto' / 'analisis_nodulos' / 'anotaciones_en_cortes.csv'
        if not prev.exists():
            raise
        df = leer_csv(prev)
        df = df.rename(columns={'lector_xml': 'lector', 'id_nodulo_del_lector': 'id_del_lector'})
        df['diametro_bbox_mm'] = np.maximum(pd.to_numeric(df.get('ancho_contorno_mm', 0), errors='coerce'),
                                            pd.to_numeric(df.get('alto_contorno_mm', 0), errors='coerce'))
        return df, str(prev)


def cluster_rois(anot, radius=12):
    if anot.empty:
        return []
    rows = []
    for (patient, sop), g in anot.groupby(['PatientID', 'SOPInstanceUID']):
        rois = []
        for _, row in g.sort_values('diametro_bbox_mm', ascending=False).iterrows():
            try:
                x, y = float(row['centro_x_px']), float(row['centro_y_px'])
            except Exception:
                continue
            group = next((item for item in rois if math.hypot(item['x']-x, item['y']-y) <= radius), None)
            if group is None:
                group = {'x': x, 'y': y, 'n': 0, 'lectores': set(), 'diam': [], 'archivo': str(row.get('archivo', '')),
                         'serie': str(row.get('SeriesInstanceUID', ''))}
                rois.append(group)
            group['n'] += 1
            group['lectores'].add(str(row.get('lector', '')))
            group['diam'].append(float(row.get('diametro_bbox_mm', float('nan'))))
        for j, item in enumerate(rois, start=1):
            known = np.asarray([v for v in item['diam'] if np.isfinite(v)],dtype=float)
            diam = float(np.median(known)) if len(known) else float('nan')
            bin_ = ('sin tamaño fiable' if not np.isfinite(diam) else ('<3 mm' if diam < 3 else ('3-6 mm' if diam < 6 else ('6-10 mm' if diam < 10 else '>=10 mm'))))
            rows.append({'PatientID': str(patient), 'SOPInstanceUID': str(sop), 'SeriesInstanceUID': item['serie'],
                         'archivo': item['archivo'], 'id_roi': f'ROI_{j:02d}', 'centro_x_px': item['x'],
                         'centro_y_px': item['y'], 'lectores_en_corte': len(item['lectores']),
                         'anotaciones_agrupadas': item['n'], 'diametro_bbox_mm': diam,
                         'grupo_tamano_bbox': bin_})
    return rows


def index_npzs(path):
    idx = defaultdict(dict)
    if not path.exists():
        return idx
    for f in sorted(path.glob('LIDC-IDRI-*/*_n*.npz')):
        try:
            with np.load(f, allow_pickle=False) as z:
                sop = str(z['SOPInstanceUID'].item())
                n = int(z['n_proyecciones'].item())
                if {'CS', 'DL'}.issubset(z.files):
                    idx[(f.parent.name, sop)][n] = str(f)
        except Exception:
            continue
    return idx



def index_npz_extensiones(base):
    root = base / 'resultados_proyecto'
    index = defaultdict(dict)
    for folder in sorted(root.glob('ampliacion_angular*')):
        if not folder.is_dir():
            continue
        for f in folder.rglob('n*.npz'):
            try:
                with np.load(f, allow_pickle=False) as z:
                    if not {'SOPInstanceUID', 'n_proyecciones', 'DL'}.issubset(z.files):
                        continue
                    sop = str(np.asarray(z['SOPInstanceUID']).item())
                    n = int(np.asarray(z['n_proyecciones']).item())
                    if n in ORIG+EXTRA:
                        index[sop][n] = str(f)
            except Exception:
                continue
    return index

def catalogo(base, out, max_per_patient=1, solo_test_externos=False):
    selected, allrows, scope = cargar_datasets(base)
    train, val, test = grupo_particion(selected)
    anot, source = cargar_anotaciones(base, allrows, out)
    rows = cluster_rois(anot)
    if not rows:
        raise RuntimeError('Las anotaciones no contienen coordenadas compatibles.')
    df = pd.DataFrame(rows)
    part = []
    for patient in df['PatientID'].astype(str):
        if patient in train:
            part.append('excluido_train')
        elif patient in test:
            part.append('test')
        elif patient in val:
            part.append('validacion')
        else:
            part.append('externo_split')
    df['estado_particion'] = part
    idx = index_npzs(base / 'resultados_proyecto' / 'deep_learning' / 'reconstrucciones_validacion')
    df['niveles_npz'] = [len(set(idx.get((p, sop), {})) & set(ORIG)) for p, sop in zip(df['PatientID'], df['SOPInstanceUID'])]
    df['npz_13_completos'] = df['niveles_npz'] == len(ORIG)
    df['estado_nuevo'] = np.where(df['npz_13_completos'], 'reutiliza_CS_DL_13', 'requiere_CS_y_DL_nuevos')
    df = df[df['estado_particion'] != 'excluido_train'].copy()
    if solo_test_externos:
        df = df[df['estado_particion'].isin(['test', 'externo_split'])].copy()
    df['prioridad'] = df['estado_particion'].map({'test': 0, 'externo_split': 1, 'validacion': 2})
    df = df.sort_values(['prioridad', 'lectores_en_corte', 'diametro_bbox_mm'], ascending=[True, False, False],na_position='last').copy()
    df['orden_corte_paciente'] = df.groupby('PatientID').cumcount() + 1
    df['seleccionado'] = df['orden_corte_paciente'] <= max_per_patient
    df.to_csv(out / 'CATALOGO_TODOS_LOS_NODULOS.csv', index=False, encoding='utf-8-sig')
    selected_df = df[df['seleccionado']].copy()
    selected_df.to_csv(out / 'CASOS_SELECCIONADOS.csv', index=False, encoding='utf-8-sig')
    escribir_json(out / 'RESUMEN_CATALOGO.json', {'fuente_cortes': scope, 'fuente_anotaciones': source,
                  'candidatos_ROI': len(df), 'pacientes_candidatos': int(df['PatientID'].nunique()),
                  'ROI_seleccionadas': len(selected_df), 'pacientes_seleccionados': int(selected_df['PatientID'].nunique()),
                  'particiones': df['estado_particion'].value_counts().to_dict(),
                  'n_nodulos_por_tamano_aproximado': df['grupo_tamano_bbox'].value_counts().to_dict(),
                  'nota': 'Cajas 2D de anotaciones de distintos lectores. No equivalen automáticamente a nódulos 3D independientes.'})
    return selected_df


def elegir_casos(df, opt, out):
    result = df.copy()
    result['diametro_bbox_mm'] = pd.to_numeric(result['diametro_bbox_mm'], errors='coerce')
    if opt.solo_test:
        result = result[result['estado_particion'] == 'test'].copy()
    if opt.min_lectores > 1:
        result = result[pd.to_numeric(result['lectores_en_corte'], errors='coerce') >= opt.min_lectores].copy()
    result = result[result['diametro_bbox_mm'] >= 3].copy()
    if result.empty:
        raise RuntimeError('No quedaron ROI elegibles tras los filtros de partición, tamaño y lectores.')
    if opt.balancear_tamanos:
        strata = ('3-6 mm', '6-10 mm', '>=10 mm')
        pools = {}
        for j, label in enumerate(strata):
            g = result[result['grupo_tamano_bbox'] == label].copy()
            if not g.empty:
                g = g.sample(frac=1, random_state=20261201 + j)
            pools[label] = list(g.index)
        ordered = []
        seen = set()
        while any(pools.values()):
            for label in strata:
                pool = pools[label]
                while pool and str(result.loc[pool[0], 'PatientID']) in seen:
                    pool.pop(0)
                if pool:
                    idx = pool.pop(0)
                    seen.add(str(result.loc[idx, 'PatientID']))
                    ordered.append(idx)
        result = result.loc[ordered].copy()
    else:
        result = result.drop_duplicates('PatientID', keep='first').copy()
    if opt.max_pacientes > 0:
        result = result.head(opt.max_pacientes).copy()
    result.to_csv(out / 'PLAN_PROCESAMIENTO.csv', index=False, encoding='utf-8-sig')
    info = {
        'pacientes': int(result['PatientID'].nunique()),
        'cortes': len(result),
        'por_tamano_2D': result['grupo_tamano_bbox'].value_counts().to_dict(),
        'por_particion': result['estado_particion'].value_counts().to_dict(),
        'aleatorizacion': 20261201 if opt.balancear_tamanos else None,
        'advertencia': 'No son nódulos 3D independientes. Se privilegia un corte por paciente.'
    }
    escribir_json(out / 'PLAN_PROCESAMIENTO_RESUMEN.json', info)
    return result

def dicom_path(base, s):
    p = Path(str(s))
    candidates = [p, base / p, base / 'resultados_proyecto' / p, base / 'data' / p,
                  base / 'lidc_idri' / p, base / 'LIDC-IDRI new' / p]
    return next((x for x in candidates if x.is_file()), None)


def reference(base, row):
    path = dicom_path(base, row['archivo'])
    if path is None:
        raise FileNotFoundError('DICOM no encontrado: ' + str(row['archivo']))
    d = pydicom.dcmread(str(path))
    if str(d.SOPInstanceUID) != str(row['SOPInstanceUID']):
        raise ValueError('Incompatibilidad UID DICOM / anotacion')
    pix = d.pixel_array.astype(np.float32)
    hu = pix * float(getattr(d, 'RescaleSlope', 1)) + float(getattr(d, 'RescaleIntercept', 0))
    ref = np.clip((hu + 1000.0) / 2000.0, 0.0, 1.0).astype(np.float32)
    if ref.shape != (512, 512):
        raise ValueError(f'Forma inesperada {ref.shape}')
    return ref, hu, str(path)


def metricas(ref, x):
    x = np.asarray(x, dtype=np.float32)
    if x.shape != ref.shape or not np.isfinite(x).all():
        raise ValueError('Prediccion invalida para metricas')
    delta = ref.astype(np.float64) - x.astype(np.float64)
    grad_ref = np.hypot(sobel(ref, axis=0), sobel(ref, axis=1))
    grad_x = np.hypot(sobel(x, axis=0), sobel(x, axis=1))
    return {'PSNR_dB': float(peak_signal_noise_ratio(ref, x, data_range=1.0)),
            'SSIM': float(structural_similarity(ref, x, data_range=1.0)),
            'MAE': float(np.mean(np.abs(delta))), 'RMSE': float(np.sqrt(np.mean(delta * delta))),
            'MAE_bordes_sobel': float(np.mean(np.abs(grad_ref - grad_x)))}


def bounding_roi(row, side):
    xc, yc = int(round(float(row['centro_x_px']))), int(round(float(row['centro_y_px'])))
    size = min(int(side), 512)
    x0 = max(0, min(xc - size//2, 512 - size))
    y0 = max(0, min(yc - size//2, 512 - size))
    return (x0, y0, x0+size, y0+size)


def recortar(im, box):
    x0, y0, x1, y1 = box
    return im[y0:y1, x0:x1]


def geometry(ref, n, astra):
    angle = np.linspace(0, np.pi, n, endpoint=False).astype(np.float32)
    pg = astra.create_proj_geom('parallel', 1.0, DET, angle)
    vg = astra.create_vol_geom(N, N)
    pid = astra.create_projector('line', pg, vg)
    op = astra.OpTomo(pid)
    sino = np.asarray(op * np.ascontiguousarray(ref, dtype=np.float32), dtype=np.float32).reshape(n, DET)
    return pg, vg, pid, op, sino


def fbp_astra(sino, pg, vg, pid, astra):
    sid = rid = aid = None
    try:
        sid = astra.data2d.create('-sino', pg, sino)
        rid = astra.data2d.create('-vol', vg)
        cfg = astra.astra_dict('FBP')
        cfg['ProjectorId'] = pid
        cfg['ProjectionDataId'] = sid
        cfg['ReconstructionDataId'] = rid
        cfg['option'] = {'FilterType': 'ram-lak'}
        aid = astra.algorithm.create(cfg)
        astra.algorithm.run(aid)
        return np.asarray(astra.data2d.get(rid), dtype=np.float32).copy()
    finally:
        if aid is not None:
            astra.algorithm.delete(aid)
        if rid is not None:
            astra.data2d.delete(rid)
        if sid is not None:
            astra.data2d.delete(sid)


def fuente_notebooks(base):
    p = base / 'notebooks'
    if not p.exists():
        return []
    a = sorted(p.rglob('*.ipynb'))
    return sorted(a, key=lambda x: (x.name.lower() != 'procesamiento_lidc_idri.ipynb', str(x)))


def recuperar_motor_cs_original(base, iteraciones):
    cache_key = (str(base.resolve()), int(iteraciones))
    cache = getattr(recuperar_motor_cs_original, '_cache', {})
    if cache_key in cache:
        return cache[cache_key]
    needed = ('calcular_tv', 'estimar_norma', 'calcular_fbp', 'calcular_cs')
    import astra
    import scipy
    import scipy.ndimage
    import scipy.sparse.linalg
    from scipy import optimize
    for path in fuente_notebooks(base):
        try:
            nb = json.loads(path.read_text(encoding='utf-8'))
            fun = {}
            const = {}
            for cell in nb.get('cells', []):
                if cell.get('cell_type') != 'code':
                    continue
                try:
                    tree = ast.parse(''.join(cell.get('source', [])))
                except SyntaxError:
                    continue
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                        fun[node.name] = node
                    elif isinstance(node, ast.Assign):
                        for tar in node.targets:
                            if isinstance(tar, ast.Name) and tar.id.isupper() and isinstance(node.value, ast.Constant) and isinstance(node.value.value, (float, int)):
                                const[tar.id] = node.value.value
            if not set(needed).issubset(fun):
                continue
            names = set(needed)
            for _ in range(15):
                more = set()
                for name in names:
                    more.update(x.id for x in ast.walk(fun[name]) if isinstance(x, ast.Name) and x.id in fun)
                if more.issubset(names):
                    break
                names.update(more)
            mod = ast.Module(body=[fun[n] for n in sorted(names)], type_ignores=[])
            ast.fix_missing_locations(mod)
            env = {'np': np, 'astra': astra, 'math': math, 'minimize': minimize, 'optimize': optimize,
                   'scipy': scipy, 'N': N, 'DETECTORES': DET, 'EPSILON_TV': .005,
                   'EPSILON': .005, 'MAX_ITER': iteraciones, 'ITERACIONES': iteraciones,
                   'ATENUACION_MAX': 4.071, 'pd': pd, 'time': time, 'Path': Path, 'sys':sys, 'ast': ast,
                   'os': __import__('os'), 'logging': __import__('logging'), 'EPSILON': .005, 'MAX_ITERACIONES':iteraciones,
                   'ITERACIONES_MAX':iteraciones, 'MAX_ATENUACION':4.071}
            env.update({k:v for k,v in const.items() if k not in ('N', 'DETECTORES')})
            if int(env.get('N', N)) != N or int(env.get('DETECTORES', DET)) != DET:
                continue
            table = symtable.symtable(ast.unparse(mod), str(path), 'exec')
            used = set()
            def collect(t):
                for s in t.get_symbols():
                    if s.is_global() and s.is_referenced():
                        used.add(s.get_name())
                for child in t.get_children():
                    collect(child)
            collect(table)
            missing = sorted(used.difference(names).difference(env).difference(dir(__builtins__) if not isinstance(__builtins__, dict) else __builtins__.keys()))
            if missing:
                msg('Notebook no recuperable por dependencias externas:', path.name, missing[:15])
                continue
            exec(compile(mod, str(path), 'exec'), env)
            cache[cache_key] = (env, str(path))
            recuperar_motor_cs_original._cache = cache
            return env, str(path)
        except Exception as exc:
            msg('Notebook rechazado:', path, repr(exc))
    raise RuntimeError('No se recuperó calcular_cs original del notebook. No se sustituye por otro método silenciosamente.')


def tv_suave(x, eps):
    dx = np.zeros_like(x)
    dy = np.zeros_like(x)
    dx[:, :-1] = x[:, 1:] - x[:, :-1]
    dy[:-1, :] = x[1:, :] - x[:-1, :]
    den = np.sqrt(dx*dx+dy*dy+eps*eps)
    gx = dx/den
    gy = dy/den
    grad = np.zeros_like(x)
    grad[:, :-1] -= gx[:, :-1]
    grad[:, 1:] += gx[:, :-1]
    grad[:-1, :] -= gy[:-1, :]
    grad[1:, :] += gy[:-1, :]
    return float(np.sum(den)), grad


def cs_tv_reserva(sino, fbp, op, n, lam, iters):
    b = sino.ravel().astype(np.float32)
    denom = float(np.dot(b, b)+1e-8)
    x0 = np.clip(fbp, 0, 1).astype(np.float64).ravel()
    def objective(flat):
        x = flat.reshape(512,512).astype(np.float32)
        res = np.asarray(op * x, dtype=np.float32).ravel() - b
        fid = .5*float(np.dot(res, res))/denom
        grad_fid = np.asarray(op.T * res.reshape(n, DET), dtype=np.float32).reshape(512,512)/denom
        tv, gtv = tv_suave(x, .005)
        return fid + lam*tv/(N*N), (grad_fid + lam*gtv/(N*N)).astype(np.float64).ravel()
    result = minimize(objective, x0, jac=True, method='L-BFGS-B', bounds=[(0,1)]*(N*N), options={'maxiter': iters, 'maxcor': 4})
    return result.x.reshape(N,N).astype(np.float32)


def extraer_imagen_salida_cs(ret):
    if isinstance(ret, np.ndarray) and ret.shape == (N,N):
        return ret.astype(np.float32)
    if isinstance(ret, (tuple, list)):
        for x in ret:
            if isinstance(x, np.ndarray) and x.shape == (N,N):
                return x.astype(np.float32)
    a = np.asarray(ret)
    if a.size == N*N:
        return a.astype(np.float32).reshape(N,N)
    raise ValueError('El motor CS original no devolvió una imagen 512x512 identificable')


def recuperar_lambda(paciente, base, fallback):
    if fallback is not None:
        if not np.isfinite(float(fallback)) or float(fallback) < 0:
            raise ValueError('lambda_tv debe ser finito y no negativo')
        return float(fallback), 'fijado_por_usuario'
    folder = base/'resultados_proyecto'/'deep_learning'/'reconstrucciones_validacion'
    local = folder/paciente
    if local.is_dir():
        for f in local.glob('*_n180.npz'):
            try:
                with np.load(f, allow_pickle=False) as z:
                    value=float(np.asarray(z['lambda_tv']).item())
                    if np.isfinite(value) and value>=0:
                        return value,'NPZ_historico_del_paciente'
            except Exception:
                continue
    cache=getattr(recuperar_lambda,'_cache',None)
    if cache is None:
        vals=[]
        for i,f in enumerate(sorted(folder.glob('LIDC-IDRI-*/*_n180.npz'))):
            if i>=150:
                break
            try:
                with np.load(f,allow_pickle=False) as z:
                    val=float(np.asarray(z['lambda_tv']).item())
                    if np.isfinite(val) and val>=0:
                        vals.append(val)
            except Exception:
                continue
        if not vals:
            raise RuntimeError('No se encontró lambda_tv en NPZ originales. Indica --lambda-tv para nuevos casos.')
        unique=np.unique(np.round(np.asarray(vals,dtype=float),12))
        if len(unique)>1:
            raise RuntimeError(f'Lambda TV no uniforme en NPZ históricos: {unique[:12]}. Fija --lambda-tv a partir del protocolo original.')
        cache=float(np.median(vals))
        recuperar_lambda._cache=cache
    return cache, 'lambda_global_del_NPZ_historico_unica'

def cargar_adaptador(path):
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'Adaptador DL no existe: {p}')
    spec = importlib.util.spec_from_file_location('adaptador_dl_usuario', str(p))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'inferir', None)):
        raise ValueError('El adaptador DL debe definir inferir(fbp, numero_proyecciones)')
    return module



def verificar_dl_global(base, idx, adapter, umbral):
    if adapter is None:
        return False, {'valido': False, 'motivo': 'No se entregó un adaptador DL'}
    astra = import_astra()
    selected, allrows, alcance = cargar_datasets(base)
    lookup = selected.drop_duplicates('SOPInstanceUID').set_index('SOPInstanceUID')
    controles_diagnostico = {'LIDC-IDRI-0337', 'LIDC-IDRI-0005', 'LIDC-IDRI-0014'}
    controls = [(p, sop, r.get(180)) for (p, sop), r in idx.items() if 180 in r and sop in lookup.index and p not in controles_diagnostico]
    controls.sort(key=lambda a: (a[0], a[1]))
    errors = []
    medidos = []
    if len({p for p, _, _ in controls}) < 10:
        return False, {'valido': False, 'motivo': 'Hay menos de 10 controles independientes del diagnóstico original', 'controles_disponibles': len(controls)}
    pacientes_usados = set()
    for patient, uid, fn in controls:
        if patient in pacientes_usados:
            continue
        try:
            row = lookup.loc[uid].copy()
            row['SOPInstanceUID'] = uid
            ref, _, dicom = reference(base, row)
            with np.load(fn, allow_pickle=False) as z:
                target = np.asarray(z['DL'], dtype=np.float32)
            pg, vg, pid, op, sino = geometry(ref, 180, astra)
            try:
                fbp = fbp_astra(sino, pg, vg, pid, astra)
            finally:
                astra.projector.delete(pid)
            predicted = np.asarray(adapter.inferir(fbp, 180), dtype=np.float32)
            if predicted.shape != target.shape or not np.isfinite(predicted).all():
                raise ValueError('Incompatibilidad en la salida del adaptador DL')
            error = float(np.mean(np.abs(predicted - target)))
            medidos.append({'PatientID': patient, 'SOPInstanceUID': uid, 'MAE_contra_NPZ_180': error})
            pacientes_usados.add(patient)
        except Exception as exc:
            errors.append({'PatientID': patient, 'SOPInstanceUID': uid, 'error': repr(exc)})
        if len(medidos) >= 20:
            break
    if len(medidos) < 10:
        return False, {'valido': False, 'motivo': 'Menos de 10 pacientes superaron los controles técnicos', 'controles_efectivos': len(medidos), 'errores': errors[:10]}
    mae_max = max(x['MAE_contra_NPZ_180'] for x in medidos)
    mae_promedio = float(np.mean([x['MAE_contra_NPZ_180'] for x in medidos]))
    ok = all(x['MAE_contra_NPZ_180'] <= umbral for x in medidos)
    result = {'valido': ok, 'tipo': 'reproduccion_de_archivos_NPZ_historicos_180', 'controles_independientes': len(medidos), 'mae_promedio': mae_promedio, 'mae_maximo': mae_max, 'umbral': umbral, 'configuracion': 'FBP_clip01; n/180; salida_x2_historica', 'escala_para_evaluacion_frente_a_referencia': 0.5, 'evaluacion_angular_superior_a_180': 'extrapolacion_no_entrenada', 'registros': medidos, 'errores': errors[:10]}
    return ok, result


def import_astra():
    try:
        import astra
        return astra
    except ImportError as exc:
        raise RuntimeError('Falta ASTRA en este entorno; NO se hará una FBP sustituta.') from exc


def save_npz(path, **kwargs):
    nuevo_dir(path.parent)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **kwargs)
    tmp.replace(path)


def save_image(path, im, high=.75):
    nuevo_dir(path.parent)
    arr = np.rint(np.clip(im, 0, high)*255/high).astype(np.uint8)
    Image.fromarray(arr, 'L').save(path)


def montage(path, imgs, high=.75, cols=4, title=''):
    if not imgs:
        return
    rows = int(math.ceil(len(imgs)/cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.25*cols, 3.55*rows))
    axes = np.asarray(axes).reshape(-1)
    for ax, (label, x) in zip(axes, imgs):
        ax.imshow(np.clip(x,0,high), cmap='gray', vmin=0, vmax=high)
        ax.set_title(label, fontsize=11)
        ax.axis('off')
    for ax in axes[len(imgs):]:
        ax.axis('off')
    fig.suptitle(title, fontsize=18)
    fig.tight_layout()
    nuevo_dir(path.parent)
    fig.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(fig)


def montage_compare(path, ref, arrays, nlist, box, high):
    labels = ['Referencia', 'FBP', 'CS-TV', 'U-Net']
    fig, axes = plt.subplots(len(labels), len(nlist), figsize=(3.05*len(nlist), 3.08*len(labels)))
    axes = np.asarray(axes).reshape(len(labels),len(nlist))
    for c,n in enumerate(nlist):
        for r, method in enumerate(labels):
            ax = axes[r,c]
            if method == 'Referencia':
                x = recortar(ref, box)
            else:
                x = arrays.get(n, {}).get(method)
                x = recortar(x, box) if x is not None else None
            if x is None:
                ax.text(.5,.5,'NO DISPONIBLE',ha='center',va='center',fontsize=9,transform=ax.transAxes)
            else:
                ax.imshow(x,cmap='gray',vmin=0,vmax=high)
            ax.axis('off')
            if r == 0:
                ax.set_title(f'{n} vistas', fontsize=12)
            if c == 0:
                ax.text(-.05,.5,method,rotation=90,transform=ax.transAxes,va='center',ha='right',fontsize=12)
    fig.tight_layout()
    nuevo_dir(path.parent)
    fig.savefig(path,dpi=170,bbox_inches='tight')
    plt.close(fig)


def make_gif(path, ref, images, label, high=.75, duration_ms=1200):
    frames = []
    for n in sorted(images):
        x = images[n]
        fig, axes = plt.subplots(1, 2, figsize=(8,4.2))
        for ax, im, title in zip(axes,[ref,x],['Referencia',f'{label} — {n} vistas']):
            ax.imshow(im,cmap='gray',vmin=0,vmax=high)
            ax.axis('off')
            ax.set_title(title)
        fig.tight_layout()
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
        frames.append(Image.fromarray(rgba[:,:,:3]).quantize(colors=255))
        plt.close(fig)
    if frames:
        nuevo_dir(path.parent)
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(duration_ms), loop=0, disposal=2, optimize=False)


def find_old_npz(idx, patient, uid, n):
    return idx.get((patient, uid), {}).get(n)


def exportar_caso(base, row, out, idx, idx_ext, options, adaptador=None, dl_verificado=False, dl_info=None, mode='todos'):
    astra = import_astra()
    patient, uid = str(row['PatientID']), str(row['SOPInstanceUID'])
    ref, hu, dicom = reference(base, row)
    box = bounding_roi(row, options.tam_roi)
    levels = ORIG if mode == 'originales' else ((240,) if mode == 'piloto' else (EXTRA if mode == 'extendidos' else ORIG+EXTRA))
    lam, lamsource = recuperar_lambda(patient, base, options.lambda_tv)
    pdir = nuevo_dir(out/'CASOS'/f'{patient}_{hash_uid(uid)}')
    meta = {'version': VERSION, 'paciente': patient, 'SOPInstanceUID': uid, 'DICOM': dicom,
            'roi': list(box), 'id_roi': str(row['id_roi']), 'grupo_tamano_bbox': str(row['grupo_tamano_bbox']),
            'particion': str(row['estado_particion']), 'motor_cs': options.motor_cs,
            'lambda_tv': lam, 'lambda_fuente': lamsource,
            'niveles': list(levels), 'scale_scenarios': ['crudo','multiplicado_0.5_hipotesis'],
            'validacion_DL_control_global': dl_info or {'valido': False},
            'dl_exploratorio_solicitado': bool(options.dl_exploratorio), 'fuentes_por_nivel': {},
            'advertencias': []}
    original = idx.get((patient, uid), {})
    results = []
    analysis = []
    images = {}
    cs_engine = None
    dl_allowed = bool(adaptador and (dl_verificado or options.dl_exploratorio))
    for n in levels:
        fn = pdir/f'n{n:04d}.npz'
        imgs = {}
        source_cs = 'no_disponible'
        source_dl = 'no_disponible'
        t_fbp = float('nan')
        t_cs = float('nan')
        if fn.is_file() and not options.recalcular:
            with np.load(fn, allow_pickle=False) as z:
                if str(z['SOPInstanceUID'].item()) != uid or int(z['n_proyecciones'].item()) != n:
                    raise ValueError('Identidad del NPZ existente no corresponde al corte y número de vistas')
                imgs = {k:np.asarray(z[k],dtype=np.float32).copy() for k in ('FBP','CS-TV','U-Net') if k in z.files}
                source_cs = str(z['fuente_CS'].item()) if 'fuente_CS' in z.files else 'desconocida'
                source_dl = str(z['fuente_DL'].item()) if 'fuente_DL' in z.files else 'desconocida'
                t_fbp = float(z['tiempo_FBP'].item()) if 'tiempo_FBP' in z.files else float('nan')
                t_cs = float(z['tiempo_CS'].item()) if 'tiempo_CS' in z.files else float('nan')
        historic = original.get(n)
        if historic and (('CS-TV' not in imgs) or ('U-Net' not in imgs)):
            with np.load(historic, allow_pickle=False) as z:
                if str(z['SOPInstanceUID'].item()) != uid or int(z['n_proyecciones'].item()) != n:
                    raise ValueError('Incompatibilidad de identidad en archivo NPZ histórico')
                if 'CS-TV' not in imgs:
                    imgs['CS-TV'] = np.asarray(z['CS'], dtype=np.float32).copy()
                    source_cs = 'NPZ_original_validacion'
                if 'U-Net' not in imgs:
                    imgs['U-Net'] = np.asarray(z['DL'], dtype=np.float32).copy()
                    source_dl = 'NPZ_original_validacion'
        require_fbp = 'FBP' not in imgs
        require_cs = 'CS-TV' not in imgs and options.motor_cs != 'ninguno'
        if require_fbp or require_cs:
            if require_cs and options.motor_cs == 'original' and cs_engine is None:
                try:
                    cs_engine, fuente_engine = recuperar_motor_cs_original(base, options.iteraciones)
                    meta['motor_cs_notebook'] = fuente_engine
                except Exception as exc:
                    meta['advertencias'].append(f'Motor CS original no recuperado: {repr(exc)}')
                    msg('ADVERTENCIA motor CS original:', repr(exc))
            pg = vg = pid = op = sino = None
            try:
                inicio = time.perf_counter()
                pg, vg, pid, op, sino = geometry(ref,n,astra)
                if require_fbp:
                    imgs['FBP'] = fbp_astra(sino,pg,vg,pid,astra)
                    t_fbp = time.perf_counter() - inicio
                if require_cs:
                    if options.motor_cs == 'original' and cs_engine is None:
                        pass
                    else:
                        inicio_cs = time.perf_counter()
                        try:
                            if options.motor_cs == 'original':
                                norma = cs_engine['estimar_norma'](op)
                                c = cs_engine['calcular_cs'](sino,imgs['FBP'],op,norma,lam)
                                imgs['CS-TV'] = extraer_imagen_salida_cs(c)
                                source_cs = 'motor_original_notebook_escala_por_verificar'
                            elif options.motor_cs == 'reserva':
                                imgs['CS-TV'] = cs_tv_reserva(sino,imgs['FBP'],op,n,lam,options.iteraciones)
                                source_cs = 'TV_reserva_NO_equivalente_al_original'
                        except Exception as exc:
                            meta['advertencias'].append(f'CS {n} vistas: {repr(exc)}')
                            msg('ADVERTENCIA CS', patient, n, repr(exc))
                        t_cs = time.perf_counter() - inicio_cs
            finally:
                if pid is not None:
                    astra.projector.delete(pid)
        if 'U-Net' not in imgs and dl_allowed:
            try:
                imgs['U-Net'] = np.asarray(adaptador.inferir(imgs['FBP'],n),dtype=np.float32)
                if dl_verificado:
                    source_dl = 'adaptador_DL_verificado_180_extrapolacion' if n>180 else 'adaptador_DL_verificado_180'
                else:
                    source_dl = 'adaptador_DL_EXPLORATORIO_no_aprobado_20_controles'
            except Exception as exc:
                meta['advertencias'].append(f'DL {n} vistas: {repr(exc)}')
                msg('ADVERTENCIA DL', patient, n, repr(exc))
        if 'FBP' not in imgs:
            raise RuntimeError('No se logró reconstruir FBP para el corte')
        if any(v.shape != ref.shape or not np.isfinite(v).all() for v in imgs.values()):
            raise ValueError('Reconstrucción con tamaño incorrecto o valores no finitos')
        data = {'FBP':imgs['FBP'], 'referencia':ref, 'SOPInstanceUID':np.asarray(uid),
                'n_proyecciones':np.int32(n),'tiempo_FBP':np.float64(t_fbp),
                'tiempo_CS':np.float64(t_cs), 'fuente_CS':np.asarray(source_cs),
                'fuente_DL':np.asarray(source_dl), 'lambda_tv':np.float64(lam),
                'motor_cs_solicitado':np.asarray(options.motor_cs),'version':np.asarray(VERSION)}
        if 'CS-TV' in imgs:
            data['CS-TV'] = imgs['CS-TV']
        if 'U-Net' in imgs:
            data['U-Net'] = imgs['U-Net']
        save_npz(fn, **data)
        images[n] = imgs
        meta['fuentes_por_nivel'][str(n)] = {'CS-TV':source_cs,'U-Net':source_dl}
        for method, im in imgs.items():
            provenance = source_cs if method == 'CS-TV' else source_dl if method == 'U-Net' else 'FBP_astra'
            if method == 'CS-TV' and source_cs == 'TV_reserva_NO_equivalente_al_original':
                name_method = 'CS-TV_reserva'
            elif method == 'U-Net' and 'EXPLORATORIO' in source_dl:
                name_method = 'U-Net_exploratoria'
            else:
                name_method = method
            variants = [('crudo',im)]
            if method == 'CS-TV' and source_cs == 'NPZ_original_validacion':
                variants.append(('multiplicado_0.5_hipotesis', im * .5))
            if method == 'U-Net' and (source_dl == 'NPZ_original_validacion' or source_dl.startswith('adaptador_DL_')):
                variants.append(('multiplicado_0.5_hipotesis', im * .5))
            for scale, val in variants:
                datum = {'PatientID':patient,'SOPInstanceUID':uid,'id_roi':str(row['id_roi']),
                         'grupo_tamano_bbox':str(row['grupo_tamano_bbox']),
                         'diametro_bbox_mm':float(row['diametro_bbox_mm']),
                         'estado_particion':str(row['estado_particion']), 'proyecciones':n,
                         'metodo':name_method, 'escala':scale,
                         'motor_CS':source_cs,'fuente_DL':source_dl,
                         't_FBP_seg':t_fbp,'t_CS_seg':t_cs,'fuente_metodo':provenance,
                         'experimental_DL':bool(method == 'U-Net' and 'EXPLORATORIO' in source_dl)}
                results.append({**datum,**metricas(ref,val)})
                analysis.append({**datum,**metricas(recortar(ref,box),recortar(val,box))})
    for path, fresh in ((pdir/'METRICAS_IMAGEN.csv',pd.DataFrame(results)),(pdir/'METRICAS_ROI.csv',pd.DataFrame(analysis))):
        if path.exists():
            previous=pd.read_csv(path)
            fresh=pd.concat([previous,fresh],ignore_index=True).drop_duplicates(['PatientID','SOPInstanceUID','id_roi','proyecciones','metodo','escala'],keep='last')
        fresh.to_csv(path,index=False)
    for n in ORIG+EXTRA:
        if n not in images:
            fn=pdir/f'n{n:04d}.npz'
            if fn.is_file():
                with np.load(fn,allow_pickle=False) as data:
                    images[n]={k:np.asarray(data[k],dtype=np.float32).copy() for k in ('FBP','CS-TV','U-Net') if k in data.files}
                    meta['fuentes_por_nivel'][str(n)]={'CS-TV':str(data['fuente_CS'].item()) if 'fuente_CS' in data.files else 'desconocida',
                                                       'U-Net':str(data['fuente_DL'].item()) if 'fuente_DL' in data.files else 'desconocida'}
    escribir_json(pdir/'PROCEDENCIA.json',meta)
    return {'datos':images,'ref':ref,'roi':box,'meta':meta,'path':pdir}

def exportar_figuras(resultado, raiz, max_galeria, index, high, display_scale, duration_ms=1200):
    if index >= max_galeria:
        return
    meta, ref, box, images = resultado['meta'], resultado['ref'], resultado['roi'], resultado['datos']
    short = hash_uid(meta['SOPInstanceUID'])
    root = nuevo_dir(raiz/'FIGURAS_CANVA'/f'{meta["paciente"]}_{short}')
    save_image(root/'Referencia_completa.png',ref,high)
    save_image(root/'Referencia_ROI.png',recortar(ref,box),high)
    meta['visualizacion_escala'] = display_scale
    def visualizar(method, image, n):
        src = meta['fuentes_por_nivel'].get(str(n),{})
        aplicar = False
        if display_scale == 'factor_0.5':
            if method == 'CS-TV' and src.get('CS-TV') == 'NPZ_original_validacion':
                aplicar = True
            if method == 'U-Net' and (src.get('U-Net') == 'NPZ_original_validacion' or str(src.get('U-Net','')).startswith('adaptador_DL_')):
                aplicar = True
        return image*.5 if aplicar else image
    vis = {}
    exploratoria = False
    for n, dic in images.items():
        vis[n] = {}
        for method,x in dic.items():
            if method == 'U-Net' and 'EXPLORATORIO' in str(meta['fuentes_por_nivel'].get(str(n),{}).get('U-Net','')):
                exploratoria = True
            arr = visualizar(method,x,n)
            vis[n][method] = arr
            prefix = method.replace('-','_')
            save_image(root/f'{prefix}_{n:04d}.png',arr,high)
            save_image(root/f'{prefix}_ROI_{n:04d}.png',recortar(arr,box),high)
    nlist = [n for n in (10,90,180,240,360,900) if n in images]
    if not nlist:
        nlist = list(sorted(images))[:5]
    montage_compare(root/'Comparacion_ROI_10_90_180_240_360_900.png',ref,vis,nlist,box,high)
    for method in ('FBP','CS-TV','U-Net'):
        sub = [(n,vis[n][method]) for n in sorted(vis) if method in vis[n]]
        if not sub:
            continue
        name = method.replace('-','_')
        title = method + (' · EXPLORATORIA SIN VALIDAR' if method=='U-Net' and exploratoria else '')
        montage(root/f'{name}_18_niveles.png', [('Referencia',ref)]+[(f'{n} vistas',x) for n,x in sub],high,cols=4,title=title)
        montage(root/f'{name}_ROI_18_niveles.png',[('Referencia',recortar(ref,box))]+[(f'{n} vistas',recortar(x,box)) for n,x in sub],high,cols=4,title=title+' ROI')
        make_gif(root/f'{name}_18_niveles.gif',ref,dict(sub),title,high,duration_ms)
        make_gif(root/f'{name}_ROI_18_niveles.gif',recortar(ref,box),{n:recortar(x,box) for n,x in sub},title,high,duration_ms)
    if exploratoria:
        (root/'ATENCION_U_NET_EXPLORATORIA.txt').write_text('Estas predicciones no superaron el control global de reproducibilidad en 20 pacientes. No usarlas como resultados definitivos.',encoding='utf-8')
    escribir_json(root/'PROCEDENCIA.json',meta)

def escenario_primario(row):
    method=str(row['metodo'])
    scale=str(row['escala'])
    source=str(row.get('fuente_metodo',''))
    if method=='FBP' and scale=='crudo':
        return 'FBP · ASTRA'
    if method=='CS-TV' and source=='NPZ_original_validacion' and scale=='multiplicado_0.5_hipotesis':
        return 'CS-TV · NPZ historico ×0,5'
    if method=='CS-TV' and source=='motor_original_notebook_escala_por_verificar' and scale=='crudo':
        return 'CS-TV · nuevo crudo (escala pendiente)'
    if method=='CS-TV_reserva' and scale=='crudo':
        return 'TV alternativa · no equivalente'
    if method=='U-Net' and source=='NPZ_original_validacion' and scale=='multiplicado_0.5_hipotesis':
        return 'U-Net · NPZ historico ×0,5'
    if method=='U-Net' and source.startswith('adaptador_DL_verificado') and scale=='multiplicado_0.5_hipotesis':
        return 'U-Net · nueva verificada ×0,5'
    if method=='U-Net_exploratoria' and source.startswith('adaptador_DL_EXPLORATORIO') and scale=='multiplicado_0.5_hipotesis':
        return 'U-Net · exploratoria ×0,5'
    return None


def consolidar(out):
    parts={'global':[],'ROI':[]}
    for case in sorted((out/'CASOS').glob('*')) if (out/'CASOS').exists() else []:
        for scope,fn in [('global','METRICAS_IMAGEN.csv'),('ROI','METRICAS_ROI.csv')]:
            path=case/fn
            if path.exists():
                parts[scope].append(pd.read_csv(path))
    if not parts['global']:
        raise RuntimeError('No hay métricas para consolidar.')
    rep=nuevo_dir(out/'REPORTES')
    total_pacientes=0
    total_roi=0
    for scope,files in parts.items():
        if not files:
            continue
        df=pd.concat(files,ignore_index=True)
        df=df.drop_duplicates(['PatientID','SOPInstanceUID','id_roi','proyecciones','metodo','escala'],keep='last')
        df['escenario']=df.apply(escenario_primario,axis=1)
        df.to_csv(rep/f'METRICAS_TODAS_{scope}.csv',index=False)
        prim=df[df['escenario'].notna()].copy()
        prim.to_csv(rep/f'METRICAS_PRINCIPALES_{scope}.csv',index=False)
        gp=prim.groupby(['PatientID','proyecciones','escenario'],as_index=False)[['PSNR_dB','SSIM','MAE','MAE_bordes_sobel']].mean()
        gp.to_csv(rep/f'METRICAS_POR_PACIENTE_{scope}.csv',index=False)
        summary=gp.groupby(['proyecciones','escenario'],as_index=False).agg(n_pacientes=('PatientID','nunique'),PSNR_media=('PSNR_dB','mean'),SSIM_media=('SSIM','mean'),MAE_media=('MAE','mean'),error_bordes_medio=('MAE_bordes_sobel','mean'))
        summary.to_csv(rep/f'RESUMEN_18_NIVELES_{scope}.csv',index=False)
        if scope=='global':
            total_pacientes=int(df['PatientID'].nunique())
        else:
            total_roi=int(df[['PatientID','SOPInstanceUID','id_roi']].drop_duplicates().shape[0])
        if scope=='ROI':
            for size,g in prim.groupby('grupo_tamano_bbox',dropna=False):
                clean=str(size).replace('>=','desde_').replace(' ','_').replace('/','_')
                g.to_csv(rep/f'ROI_GRUPO_{clean}.csv',index=False)
        comparisons=[]
        pvt=gp.pivot_table(index=['PatientID','proyecciones'],columns='escenario',values='SSIM',aggfunc='mean')
        scenario_names=list(pvt.columns)
        rng=np.random.default_rng(20261201)
        for a in range(len(scenario_names)):
            for b in range(a+1,len(scenario_names)):
                left,right=scenario_names[a],scenario_names[b]
                if 'alternativa' in left.lower() or 'alternativa' in right.lower():
                    continue
                if 'exploratoria' in left.lower() or 'exploratoria' in right.lower():
                    continue
                paire=pvt[[left,right]].dropna()
                for n,group in paire.groupby(level='proyecciones'):
                    dif=(group[left]-group[right]).to_numpy()
                    if dif.size>=2:
                        boot=rng.choice(dif,size=(1000,len(dif)),replace=True).mean(axis=1)
                        lo,hi=np.percentile(boot,[2.5,97.5])
                    else:
                        lo,hi=float('nan'),float('nan')
                    comparisons.append({'proyecciones':int(n),'metodo_A':left,'metodo_B':right,'n_pacientes_pareados':int(len(dif)),
                                        'diferencia_SSIM_A_menos_B':float(np.mean(dif)),'IC95_inf':float(lo),'IC95_sup':float(hi),
                                        'advertencia':'Comparación descriptiva; las diferencias de escala no están completamente resueltas.'})
        pd.DataFrame(comparisons,columns=['proyecciones','metodo_A','metodo_B','n_pacientes_pareados','diferencia_SSIM_A_menos_B','IC95_inf','IC95_sup','advertencia']).to_csv(rep/f'DIFERENCIAS_PAREADAS_{scope}.csv',index=False)
        fig,axes=plt.subplots(1,3,figsize=(16,5))
        for name,g in summary.groupby('escenario'):
            g=g.sort_values('proyecciones')
            for ax,col,title in zip(axes,['PSNR_media','SSIM_media','MAE_media'],['PSNR (dB)','SSIM','MAE']):
                ax.plot(g['proyecciones'],g[col],marker='o',markersize=3,label=name)
                ax.axvline(180,color='gray',linestyle='--',linewidth=.6)
                ax.set_title(title)
                ax.set_xlabel('Vistas simuladas')
                ax.grid(alpha=.2)
        handles, labels=axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=2,fontsize=9)
        fig.suptitle('Resultados exploratorios según fuente de reconstrucción · '+scope)
        fig.tight_layout(rect=[0,.15,1,.95])
        fig.savefig(rep/f'GRAFICOS_18_NIVELES_{scope}.png',dpi=170,bbox_inches='tight')
        plt.close(fig)
    info={'cortes':len(parts['global']),'pacientes':total_pacientes,'ROI_2D_evaluadas':total_roi,
          'advertencias':['CS y U-Net en NPZ históricos tienen escala ×0,5 como hipótesis.','CS-TV nuevo se reporta crudo y separado hasta verificar su escala.','U-Net exploratoria no se integra a comparaciones pareadas principales.','Nódulos delimitados por ROI 2D: no se han calculado Dice ni sensibilidad diagnóstica.','Los 18 niveles son proyecciones paralelas simuladas, no parámetros de dosis clínica.'],
          'metrica':'PSNR/SSIM/MAE basados en referencia DICOM normalizada, con data_range=1.0; sin clip antes de medir.'}
    escribir_json(rep/'RESUMEN_METODOLOGICO.json',info)
    msg('Reportes:',rep,'| pacientes',total_pacientes,'ROI',total_roi)

def reportes_visualizaciones_adicionales(out):
    rep=out/'REPORTES'
    f=rep/'METRICAS_PRINCIPALES_ROI.csv'
    if not f.exists():
        return
    df=pd.read_csv(f)
    if df.empty:
        return
    summary_size=[]
    strata=['3-6 mm','6-10 mm','>=10 mm']
    fig,axes=plt.subplots(1,3,figsize=(16,5),sharey=True)
    for j,sz in enumerate(strata):
        part=df[df['grupo_tamano_bbox']==sz]
        gp=part.groupby(['PatientID','proyecciones','escenario'],as_index=False)['SSIM'].mean()
        h=gp.groupby(['proyecciones','escenario'],as_index=False).agg(SSIM=('SSIM','mean'),n_pacientes=('PatientID','nunique'))
        for name,g in h.groupby('escenario'):
            axes[j].plot(g['proyecciones'],g['SSIM'],marker='o',markersize=3,label=name)
        axes[j].set_title('ROI '+sz)
        axes[j].set_xlabel('Proyecciones')
        axes[j].axvline(180,color='gray',linestyle='--',linewidth=.8)
        axes[j].grid(alpha=.2)
        for _,r in h.iterrows():
            summary_size.append({'grupo':sz,'escenario':r['escenario'],'proyecciones':int(r['proyecciones']),
                                 'SSIM_media':float(r['SSIM']),'n_pacientes':int(r['n_pacientes'])})
    axes[0].set_ylabel('SSIM ROI')
    handles,labels=axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.05),ncol=2,fontsize=9)
    fig.suptitle('SSIM por tamaño aproximado de la ROI 2D')
    fig.tight_layout(rect=[0,.16,1,.96])
    fig.savefig(rep/'SSIM_POR_TAMANO_NODULO.png',dpi=180,bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(summary_size).to_csv(rep/'SSIM_POR_TAMANO_NODULO.csv',index=False)
    ag=df.groupby(['PatientID','proyecciones','escenario'],as_index=False)['SSIM'].mean()
    heat=ag.groupby(['escenario','proyecciones'],as_index=False).agg(SSIM=('SSIM','mean'),n=('PatientID','nunique'))
    names=list(dict.fromkeys(heat['escenario']))
    levels=list(ORIG+EXTRA)
    matrix=np.full((len(names),len(levels)),np.nan)
    for i,name in enumerate(names):
        sub=heat[heat['escenario']==name].set_index('proyecciones')
        for j,n in enumerate(levels):
            if n in sub.index:
                matrix[i,j]=float(sub.loc[n,'SSIM'])
    fig,ax=plt.subplots(figsize=(14,max(3.5,0.62*len(names)+1.5)))
    im=ax.imshow(np.ma.masked_invalid(matrix),cmap='viridis',aspect='auto',vmin=0,vmax=1)
    ax.set_yticks(range(len(names)),names)
    ax.set_xticks(range(len(levels)),[str(n) for n in levels],rotation=45)
    ax.set_title('SSIM de ROI por escenario: celdas vacías = datos no disponibles')
    ax.set_xlabel('Vistas simuladas')
    for i in range(len(names)):
        for j in range(len(levels)):
            if np.isfinite(matrix[i,j]):
                ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=7,color=('white' if matrix[i,j]<.55 else 'black'))
    fig.colorbar(im,ax=ax,label='SSIM ROI')
    fig.tight_layout()
    fig.savefig(rep/'MAPA_SSIM_18_NIVELES.png',dpi=180,bbox_inches='tight')
    plt.close(fig)
    tmp=df[['PatientID','SOPInstanceUID','proyecciones','t_FBP_seg','t_CS_seg']].drop_duplicates()
    curves=[]
    for c,label in [('t_FBP_seg','FBP'),('t_CS_seg','CS-TV nuevo')]:
        g=tmp.groupby('proyecciones',as_index=False)[c].median()
        g=g[np.isfinite(g[c])]
        if not g.empty:
            curves.append((label,g['proyecciones'].to_numpy(),g[c].to_numpy()))
    if curves:
        fig,ax=plt.subplots(figsize=(10,5))
        for label,x,y in curves:
            ax.plot(x,y,'o-',label=label)
        ax.set_xlabel('Proyecciones')
        ax.set_ylabel('Tiempo mediano registrado (s)')
        ax.set_title('Tiempo de cálculo por método')
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(rep/'COSTO_COMPUTACIONAL.png',dpi=170)
        plt.close(fig)

def main():
    opt = argumentos()
    if opt.dl_exploratorio and not opt.adaptador_dl:
        raise SystemExit('Para DL exploratoria debes indicar --adaptador-dl con el archivo de la U-Net.')
    base = opt.base
    out = nuevo_dir(base/'resultados_proyecto'/'figuras_presentacion'/opt.salida)
    if opt.modo == 'validar-unet':
        idx = index_npzs(base/'resultados_proyecto'/'deep_learning'/'reconstrucciones_validacion')
        adaptador = cargar_adaptador(opt.adaptador_dl)
        valido,informe = verificar_dl_global(base,idx,adaptador,opt.umbral_validacion_dl)
        escribir_json(out/'CONTROL_REPRODUCIBILIDAD_UNET.json',informe)
        msg('U-Net reproducible:',valido,'| pacientes:',informe.get('controles_independientes',0),'| MAE maximo:',informe.get('mae_maximo','sin_datos'))
        return
    if opt.modo in ('catalogo','piloto','ejecutar','todo','completar-dl'):
        plan = out/'CASOS_SELECCIONADOS.csv'
        existing = [opt.catalogo_ruta,plan,base/'resultados_proyecto'/'figuras_presentacion'/'ESTUDIO_NODULOS_18_NIVELES'/'CASOS_SELECCIONADOS.csv',base/'resultados_proyecto'/'figuras_presentacion'/'ESTUDIO_NODULOS_18_NIVELES_REV2'/'CASOS_SELECCIONADOS.csv']
        found = next((p for p in existing if p is not None and p.is_file()), None)
        if (opt.usar_catalogo_existente or opt.catalogo_ruta is not None) and found:
            df = leer_csv(found)
            msg('Reutilizando catálogo existente:',found)
        else:
            df = catalogo(base,out,opt.cortes_por_paciente,opt.solo_prueba_externos)
        msg('ROI en catálogo:',len(df),'Pacientes:',df.PatientID.nunique())
        if opt.modo == 'catalogo':
            msg('Catálogo:',out/'CATALOGO_TODOS_LOS_NODULOS.csv')
            return
        df = elegir_casos(df,opt,out)
        idx = index_npzs(base/'resultados_proyecto'/'deep_learning'/'reconstrucciones_validacion')
        idx_ext = defaultdict(dict)
        adaptador = cargar_adaptador(opt.adaptador_dl)
        informe_path = out/'CONTROL_REPRODUCIBILIDAD_UNET.json'
        if adaptador and informe_path.is_file():
            info = json.loads(informe_path.read_text(encoding='utf-8'))
            valido = bool(info.get('valido',False))
        elif adaptador:
            valido,info = verificar_dl_global(base,idx,adaptador,opt.umbral_validacion_dl)
            escribir_json(informe_path,info)
        else:
            valido,info = False,{'valido':False,'motivo':'No se suministró adaptador U-Net'}
            escribir_json(informe_path,info)
        msg('Control U-Net:',valido,'| Exploratoria solicitada:',opt.dl_exploratorio)
        if opt.modo == 'piloto':
            df = df.head(1).copy()
            if opt.niveles=='todos':
                opt.niveles='piloto'
        msg('Cortes a procesar:',len(df),'| niveles:',opt.niveles,'| motor CS:',opt.motor_cs)
        failures=[]
        count=0
        for i,(_,row) in enumerate(df.iterrows(),start=1):
            try:
                msg(f'[{i}/{len(df)}] {row["PatientID"]} corte {str(row["SOPInstanceUID"])[-14:]}')
                data=exportar_caso(base,row,out,idx,idx_ext,opt,adaptador,valido,info,opt.niveles)
                exportar_figuras(data,out,opt.max_galeria,count,opt.escala_visual,opt.escala_presentacion,opt.duracion_frame_ms)
                count+=1
            except KeyboardInterrupt:
                msg('Interrumpido; se conservan los archivos de cada nivel ya guardados.')
                break
            except Exception as exc:
                msg('ERROR',repr(exc))
                failures.append({'paciente':str(row['PatientID']),'sop':str(row['SOPInstanceUID']),'error':repr(exc),'traceback':traceback.format_exc()[-2500:]})
        escribir_json(out/'ERRORES_PROCESAMIENTO.json',failures)
        if not (out/'CASOS').exists():
            raise RuntimeError('Ningún caso procesado. Revisa ERRORES_PROCESAMIENTO.json')
    if opt.modo in ('piloto','ejecutar','analizar','todo','completar-dl'):
        consolidar(out)
        reportes_visualizaciones_adicionales(out)
    msg('Resultados:',out)

if __name__=='__main__':
    main()
