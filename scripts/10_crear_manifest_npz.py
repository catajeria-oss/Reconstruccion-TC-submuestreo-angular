import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from _comun_experimentos_tc import npz_escalar


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resultados', type=Path, required=True)
    parser.add_argument('--salida', type=Path, required=True)
    parser.add_argument('--porcion-train', type=float, default=0.70)
    parser.add_argument('--porcion-val', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if not (0 < args.porcion_train < 1 and 0 < args.porcion_val < 1 and args.porcion_train + args.porcion_val < 1):
        raise ValueError('Las proporciones deben ser positivas y sumar menos de uno')
    filas = []
    for ruta in sorted(args.resultados.rglob('*.npz')):
        try:
            with np.load(ruta, allow_pickle=False) as datos:
                if not {'FBP','referencia','n_proyecciones'}.issubset(datos.files):
                    continue
                paciente = str(npz_escalar(datos, 'PatientID', ''))
                if not paciente:
                    paciente = next((p for p in ruta.parts if p.startswith('LIDC-IDRI-')), '')
                if not paciente:
                    raise ValueError('Falta PatientID: ' + str(ruta))
                filas.append(dict(ruta_npz=str(ruta.resolve()), PatientID=paciente))
        except (OSError, ValueError) as exc:
            print('Se omite:', ruta, exc)
    if not filas:
        raise ValueError('No se encontraron NPZ de pares FBP-referencia')
    pacientes = sorted(set(x['PatientID'] for x in filas))
    if len(pacientes) < 3:
        raise ValueError('Se requieren al menos tres pacientes para separar train, val y test')
    rng = np.random.default_rng(args.seed)
    pacientes = list(rng.permutation(pacientes))
    n_train = max(1, int(len(pacientes) * args.porcion_train))
    n_val = max(1, int(len(pacientes) * args.porcion_val))
    if n_train + n_val >= len(pacientes):
        n_train = len(pacientes) - 2
        n_val = 1
    grupos = {p: 'train' for p in pacientes[:n_train]}
    grupos.update({p: 'val' for p in pacientes[n_train:n_train+n_val]})
    grupos.update({p: 'test' for p in pacientes[n_train+n_val:]})
    for fila in filas:
        fila['split'] = grupos[fila['PatientID']]
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    tabla = pd.DataFrame(filas).sort_values(['PatientID', 'ruta_npz'])
    tabla.to_csv(args.salida, index=False, encoding='utf-8-sig')
    print('Pares:', len(tabla))
    print('Pacientes por partición:', tabla.groupby('split')['PatientID'].nunique().to_dict())
    print('Este split es nuevo y no reproduce necesariamente la división histórica')


if __name__ == '__main__':
    main()
