import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _comun_experimentos_tc import NIVELES_13, npz_escalar, clave_imagen


def figuras_metricas(archivo_csv, salida):
    tabla = pd.read_csv(archivo_csv)
    for metrica in ('PSNR', 'SSIM', 'MAE'):
        if metrica not in tabla.columns:
            continue
        promedio = tabla.groupby(['n_proyecciones', 'metodo'], as_index=False)[metrica].mean()
        fig, ax = plt.subplots(figsize=(9, 5))
        for metodo, filas in promedio.groupby('metodo'):
            filas = filas.sort_values('n_proyecciones')
            ax.plot(filas['n_proyecciones'], filas[metrica], marker='o', label=metodo)
        ax.set_xlabel('Número de proyecciones')
        ax.set_ylabel(metrica + (' (dB)' if metrica == 'PSNR' else ''))
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(salida / f'grafico_{metrica.lower()}.png', dpi=180)
        plt.close(fig)


def montaje(carpeta, sop, metodo, salida):
    coleccion = {}
    referencia = None
    for ruta in sorted(carpeta.rglob('*.npz')):
        with np.load(ruta, allow_pickle=False) as datos:
            if str(npz_escalar(datos, 'SOPInstanceUID', '')) != sop:
                continue
            n = npz_escalar(datos, 'n_proyecciones')
            if n is None or int(n) not in NIVELES_13:
                continue
            imagen = clave_imagen(datos, (metodo,))
            if imagen is None:
                continue
            coleccion[int(n)] = imagen
            if referencia is None:
                referencia = clave_imagen(datos, ('referencia',))
    if not coleccion:
        raise ValueError('No se encontraron NPZ correspondientes a SOP, método y 13 niveles')
    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    axes = axes.ravel()
    if referencia is not None:
        axes[0].imshow(referencia, cmap='gray')
        axes[0].set_title('Referencia')
    else:
        axes[0].text(0.5, 0.5, 'Referencia no disponible', ha='center', va='center', transform=axes[0].transAxes)
    for i, n in enumerate(NIVELES_13, 1):
        if n in coleccion:
            axes[i].imshow(coleccion[n], cmap='gray')
        else:
            axes[i].text(0.5, 0.5, 'Sin datos', ha='center', va='center', transform=axes[i].transAxes)
        axes[i].set_title(f'{metodo}: {n} vistas')
    for i in (14, 15):
        axes[i].axis('off')
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(salida / f'montaje_{metodo}_13_niveles.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metricas-csv', type=Path)
    parser.add_argument('--resultados-npz', type=Path)
    parser.add_argument('--sop')
    parser.add_argument('--metodo', choices=('FBP','CS','DL'), default='FBP')
    parser.add_argument('--salida', type=Path, required=True)
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    if not args.metricas_csv and not (args.resultados_npz and args.sop):
        parser.error('Especifica --metricas-csv o --resultados-npz y --sop')
    if args.metricas_csv:
        figuras_metricas(args.metricas_csv, args.salida)
    if args.resultados_npz and args.sop:
        montaje(args.resultados_npz, args.sop, args.metodo, args.salida)
    print('Figuras guardadas en:', args.salida)


if __name__ == '__main__':
    main()
