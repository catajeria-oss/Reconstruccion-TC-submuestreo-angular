import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import estudio_tc_nodulos_final_reanudable as tc


def argumentos():
    p = argparse.ArgumentParser(description='Inspección de controles U-Net que no reproducen los NPZ históricos')
    p.add_argument('--base', type=Path, default=Path(r'.'))
    p.add_argument('--adaptador-dl', type=Path, default=Path(r'.\notebooks\adaptador_unet_factor2_diagnostico.py'))
    p.add_argument('--control', type=Path, default=None)
    p.add_argument('--umbral', type=float, default=.02)
    return p.parse_args()


def estadisticas(im):
    arr=np.asarray(im,dtype=np.float32)
    return {'media':float(arr.mean()),'std':float(arr.std()),'min':float(arr.min()),
            'p01':float(np.quantile(arr,.01)),'p99':float(np.quantile(arr,.99)),
            'max':float(arr.max()),'fraccion_mayor_uno':float(np.mean(arr>1))}


def comparaciones(ref, fbp, real, pred, info):
    raw_ref=real*.5
    predicted=pred*.5
    delta=np.abs(raw_ref-predicted)
    p=pred.reshape(-1).astype(np.float64)
    r=real.reshape(-1).astype(np.float64)
    var=float(np.var(p))
    a=float(np.cov(p,r,bias=True)[0,1]/var) if var>0 else 0.0
    b=float(np.mean(r)-a*np.mean(p))
    mae_reg=float(np.mean(np.abs(r-(a*p+b))))
    h,w=ref.shape
    quadrants=[]
    for name,area in [('superior_izq',delta[:h//2,:w//2]),('superior_der',delta[:h//2,w//2:]),
                      ('inferior_izq',delta[h//2:,:w//2]),('inferior_der',delta[h//2:,w//2:])]:
        quadrants.append((name,float(np.mean(area))))
    d={'PatientID':info['PatientID'],'SOPInstanceUID':info['SOPInstanceUID'],
       'MAE_historico_vs_inferencia':float(np.mean(np.abs(real-pred))),
       'MAE_historico_half_vs_referencia':float(np.mean(np.abs(raw_ref-ref))),
       'MAE_inferencia_half_vs_referencia':float(np.mean(np.abs(predicted-ref))),
       'MAE_historico_vs_afin_pred':mae_reg,'afin_pendiente_diagnostico':a,'afin_intercepto_diagnostico':b,
       'media_fbp':float(fbp.mean()),'media_referencia':float(ref.mean()),
       'media_npz_historico':float(real.mean()),'media_prediccion':float(pred.mean()),
       'max_error_puntual':float(delta.max())}
    d.update({k:v for k,v in quadrants})
    fig,axes=plt.subplots(2,3,figsize=(13.5,9))
    panels=[('Referencia DICOM',ref),('FBP ASTRA · 180',fbp),('U-Net NPZ histórico ×0,5',raw_ref),
            ('U-Net actual ×0,5',predicted),('Diferencia absoluta',delta),('Diferencia en ROI central',delta[190:318,190:318])]
    for ax,(title,x) in zip(axes.ravel(),panels):
        ax.imshow(x,cmap=('magma' if 'Diferencia' in title else 'gray'),vmin=0,vmax=(.08 if 'Diferencia' in title else .7))
        ax.set_title(title,fontsize=11)
        ax.axis('off')
    fig.suptitle(f"{info['PatientID']} · MAE={d['MAE_historico_vs_inferencia']:.4f}",fontsize=15)
    fig.tight_layout()
    return d,fig,{'referencia':estadisticas(ref),'fbp':estadisticas(fbp),'npz_historico':estadisticas(real),'inferencia':estadisticas(pred)}


def main():
    args=argumentos()
    root=args.base/'resultados_proyecto'/'figuras_presentacion'
    control=args.control
    if control is None:
        candidates=[root/'ESTUDIO_NODULOS_18_NIVELES_REV2'/'CONTROL_REPRODUCIBILIDAD_UNET.json',
                    root/'ESTUDIO_TC_FINAL_V3'/'CONTROL_REPRODUCIBILIDAD_UNET.json']
        control=next((x for x in candidates if x.is_file()),None)
    if control is None or not control.is_file():
        raise FileNotFoundError('No se encuentra CONTROL_REPRODUCIBILIDAD_UNET.json; indica --control')
    report=json.loads(control.read_text(encoding='utf-8'))
    bad=[x for x in report.get('registros',[]) if float(x.get('MAE_contra_NPZ_180',0))>args.umbral]
    if not bad:
        print('No hay controles que superen el umbral solicitado.')
        return
    out=root/'DIAGNOSTICO_UNET_TRES_CASOS'
    out.mkdir(parents=True,exist_ok=True)
    adaptador=tc.cargar_adaptador(str(args.adaptador_dl))
    selected,_,_=tc.cargar_datasets(args.base)
    look=selected.drop_duplicates('SOPInstanceUID').set_index('SOPInstanceUID')
    idx=tc.index_npzs(args.base/'resultados_proyecto'/'deep_learning'/'reconstrucciones_validacion')
    astra=tc.import_astra()
    rows=[]
    detalles={}
    for x in bad:
        patient,uid=str(x['PatientID']),str(x['SOPInstanceUID'])
        try:
            if uid not in look.index:
                raise RuntimeError('No está en dataset_experimental.csv')
            record=look.loc[uid].copy()
            record['SOPInstanceUID']=uid
            ref,hu,dicom=tc.reference(args.base,record)
            filename=idx[(patient,uid)][180]
            with np.load(filename,allow_pickle=False) as z:
                hist=np.asarray(z['DL'],dtype=np.float32)
            pg,vg,pid,op,sino=tc.geometry(ref,180,astra)
            try:
                fbp=tc.fbp_astra(sino,pg,vg,pid,astra)
            finally:
                astra.projector.delete(pid)
            pred=np.asarray(adaptador.inferir(fbp,180),dtype=np.float32)
            metrics,fig,stats=comparaciones(ref,fbp,hist,pred,x)
            fig.savefig(out/f'{patient}_comparacion.png',dpi=180,bbox_inches='tight')
            plt.close(fig)
            np.savez_compressed(out/f'{patient}_matrices_diagnostico.npz',referencia=ref,fbp=fbp,npz_historico=hist,pred_actual=pred)
            rows.append(metrics)
            detalles[patient]={'resumen':metrics,'rangos':stats,'dicom':dicom,'npz_historico':filename}
            print(patient,'| MAE=',round(metrics['MAE_historico_vs_inferencia'],5), '| ajuste afín diagnóstico',round(metrics['afin_pendiente_diagnostico'],5),round(metrics['afin_intercepto_diagnostico'],5),flush=True)
        except Exception as exc:
            detalles[patient]={'error':repr(exc)}
            print('ERROR',patient,repr(exc),flush=True)
    pd.DataFrame(rows).to_csv(out/'RESUMEN_CASOS_DISCREPANTES.csv',index=False)
    (out/'DIAGNOSTICO_DETALLADO.json').write_text(json.dumps(detalles,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Archivos:',out)


if __name__=='__main__':
    main()
