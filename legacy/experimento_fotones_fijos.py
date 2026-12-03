import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estudio_nodulos_18_niveles import (
    ORIG, EXTRA, N, DET, catalogo, reference, bounding_roi, recortar,
    geometry, fbp_astra, import_astra, metricas, nuevo_dir, escribir_json,
    hash_uid, save_image, montage
)


def argumentos():
    p = argparse.ArgumentParser(description='Piloto de ruido Poisson con presupuesto total fijo de fotones incidentes. NO estima dosis clinica.')
    p.add_argument('--base',type=Path,default=Path(r'.'))
    p.add_argument('--max-pacientes',type=int,default=3)
    p.add_argument('--presupuesto',type=float,default=2e9)
    p.add_argument('--mu-agua-mm',type=float,default=.02)
    p.add_argument('--semilla',type=int,default=20261201)
    p.add_argument('--niveles',choices=('cortos','todos'),default='cortos')
    p.add_argument('--recalcular',action='store_true')
    return p.parse_args()


def leer_espaciado_mm(dicom_path):
    import pydicom
    d=pydicom.dcmread(str(dicom_path),stop_before_pixels=True)
    ps=getattr(d,'PixelSpacing',None)
    if ps is None or len(ps)<2:
        raise ValueError('El DICOM no contiene PixelSpacing confiable. No se asignan coeficientes fisicos por píxel.')
    p1,p2=float(ps[0]),float(ps[1])
    if not (0 < p1 < 5 and 0 < p2 < 5 and abs(p1-p2)/max(p1,p2)<.03):
        raise ValueError('Este piloto de geometria cuadrada exige pixel isotropico aproximado')
    return .5*(p1+p2)


def main():
    args=argumentos()
    if not args.presupuesto>0 or not args.mu_agua_mm>0:
        raise ValueError('Presupuesto y mu-agua deben ser positivos')
    astra=import_astra()
    out=nuevo_dir(args.base/'resultados_proyecto'/'figuras_presentacion'/'RUIDO_POISSON_FOTONES_FIJOS_EXPLORATORIO')
    cases=catalogo(args.base,out,1,True)
    cases=cases.drop_duplicates('PatientID')
    if args.max_pacientes>0:
        cases=cases.head(args.max_pacientes)
    niveles=(10,30,90,180,360,900) if args.niveles=='cortos' else ORIG+EXTRA
    filas=[]
    errores=[]
    for i,(_,row) in enumerate(cases.iterrows()):
        patient,uid=str(row['PatientID']),str(row['SOPInstanceUID'])
        print(f'[{i+1}/{len(cases)}] {patient} {uid[-12:]}',flush=True)
        try:
            ref,hu,path=reference(args.base,row)
            spacing=leer_espaciado_mm(path)
            mu=(args.mu_agua_mm*spacing*np.maximum(1+hu/1000.,0.)).astype(np.float32)
            box=bounding_roi(row,112)
            saved=[]
            case=nuevo_dir(out/'CASOS'/f'{patient}_{hash_uid(uid)}')
            rng=np.random.default_rng(args.semilla+i)
            for n in niveles:
                n0=args.presupuesto/(n*DET)
                pg,vg,pid,op,proj=geometry(mu,n,astra)
                try:
                    expected=np.maximum(n0*np.exp(-np.maximum(proj,0)),1e-8)
                    observed=rng.poisson(expected).astype(np.float32)
                    sino=-np.log((observed+.5)/(n0+.5)).astype(np.float32)
                    recon=fbp_astra(sino,pg,vg,pid,astra)
                finally:
                    astra.projector.delete(pid)
                hu_rec=(recon/(args.mu_agua_mm*spacing)-1)*1000
                result=np.clip((hu_rec+1000)/2000,0,1).astype(np.float32)
                row_common={'PatientID':patient,'SOPInstanceUID':uid,'proyecciones':n,
                            'fotones_incidentes_totales':args.presupuesto,
                            'fotones_incidentes_por_detector_y_vista':n0,
                            'PixelSpacing_mm':spacing,'modelo':'monoenergetico_mu_agua_aproximada+Poisson'}
                filas.append({**row_common,'tipo':'imagen',**metricas(ref,result)})
                filas.append({**row_common,'tipo':'ROI_nodulo',**metricas(recortar(ref,box),recortar(result,box))})
                save_image(case/f'FBP_ruido_{n:04d}.png',result)
                save_image(case/f'FBP_ROI_ruido_{n:04d}.png',recortar(result,box))
                saved.append((f'{n} vistas',recortar(result,box)))
            montage(case/'MOSAICO_NODULO_RUIDO.png',[('Referencia',recortar(ref,box))]+saved,.75,title='Presupuesto total de fotones fijo · FBP · experimento conceptual')
            escribir_json(case/'PROCEDENCIA.json',{'DICOM':path,'nodos':list(niveles),'semilla':args.semilla+i,
                'fotones_incidentes_totales':args.presupuesto,'mu_agua_mm':args.mu_agua_mm,
                'PixelSpacing_mm':spacing,'advertencia':'Modelo de Poisson monoenergetico simplificado, sin calibracion, NO dosis en mSv y NO simulacion de un escaner clinico.'})
        except KeyboardInterrupt:
            break
        except Exception as exc:
            errores.append({'PatientID':patient,'SOPInstanceUID':uid,'error':repr(exc)})
            print('ERROR:',repr(exc),flush=True)
    if filas:
        df=pd.DataFrame(filas)
        df.to_csv(out/'METRICAS_RUIDO_CON_FOTONES_FIJOS.csv',index=False)
        df.groupby(['proyecciones','tipo'],as_index=False)[['PSNR_dB','SSIM','MAE','MAE_bordes_sobel']].mean().to_csv(out/'PROMEDIOS_EXPLORATORIOS.csv',index=False)
        fig,axes=plt.subplots(1,2,figsize=(11,4.2))
        for name,g in df.groupby('tipo'):
            x=g.groupby('proyecciones',as_index=False)[['PSNR_dB','SSIM']].mean()
            axes[0].plot(x['proyecciones'],x['PSNR_dB'],'o-',label=name)
            axes[1].plot(x['proyecciones'],x['SSIM'],'o-',label=name)
        for ax,ttl in zip(axes,['PSNR','SSIM']):
            ax.set_title(ttl+' · presupuesto de fotones fijo')
            ax.set_xlabel('Vistas')
            ax.grid(alpha=.2)
        axes[0].set_ylabel('PSNR (dB)')
        axes[1].set_ylabel('SSIM')
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(out/'CURVAS_RUIDO_FOTONES_FIJOS.png',dpi=180)
        plt.close(fig)
    escribir_json(out/'ERRORES.json',errores)
    print('Resultados:',out,flush=True)


if __name__=='__main__':
    main()
