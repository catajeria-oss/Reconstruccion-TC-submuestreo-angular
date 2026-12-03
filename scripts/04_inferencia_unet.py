import argparse
from pathlib import Path
import numpy as np
import torch
from _comun_experimentos_tc import elegir_rango, npz_escalar, calcular_metricas
from _unet_residual_2canales import cargar_modelo, construir_entrada


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--entrada', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--salida', type=Path, required=True)
    parser.add_argument('--data-range', type=float)
    parser.add_argument('--factor-salida', type=float, default=1.0)
    parser.add_argument('--clip-entrada', type=float)
    args = parser.parse_args()
    dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    modelo = cargar_modelo(args.checkpoint, dispositivo)
    with np.load(args.entrada, allow_pickle=False) as datos:
        fbp = np.asarray(datos['FBP'], dtype=np.float32)
        referencia = np.asarray(datos['referencia'], dtype=np.float32) if 'referencia' in datos.files else None
        n = int(npz_escalar(datos, 'n_proyecciones'))
        paciente = str(npz_escalar(datos, 'PatientID', ''))
        sop = str(npz_escalar(datos, 'SOPInstanceUID', ''))
        rango = elegir_rango(datos, args.data_range)
    fbp_entrada = np.clip(fbp, 0, args.clip_entrada) if args.clip_entrada is not None else fbp
    with torch.no_grad():
        prediccion = modelo(construir_entrada(fbp_entrada, n).to(dispositivo)).cpu().numpy()[0, 0]
    sin_recortar = prediccion.astype(np.float32) * args.factor_salida
    dl = np.clip(sin_recortar, 0.0, rango).astype(np.float32)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    salida = dict(FBP=fbp, DL=dl, DL_sin_recortar=sin_recortar, n_proyecciones=n,
                  PatientID=paciente, SOPInstanceUID=sop, data_range=rango,
                  checkpoint=str(args.checkpoint), factor_salida=args.factor_salida,
                  clip_entrada=-1.0 if args.clip_entrada is None else args.clip_entrada,
                  motor='inferencia_reimplementacion_unet_residual_2canales')
    if referencia is not None:
        salida['referencia'] = referencia
        print('Métricas:', calcular_metricas(referencia, dl, rango))
    np.savez_compressed(args.salida, **salida)
    print('Archivo:', args.salida)


if __name__ == '__main__':
    main()
