import ast
import inspect
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_MODELO = None
_ORIGEN = None


def buscar_base():
    here = Path(__file__).resolve().parent
    for root in (here, here.parent, Path(r'.')):
        if (root/'resultados_proyecto'/'deep_learning').is_dir():
            return root
    raise FileNotFoundError('No encuentro resultados_proyecto/deep_learning al lado del notebook')


def extraer_clases_y_funciones(path):
    content=json.loads(path.read_text(encoding='utf-8'))
    defs={}
    for c in content.get('cells',[]):
        if c.get('cell_type')!='code':
            continue
        try:
            tree=ast.parse(''.join(c.get('source',[])))
        except SyntaxError:
            continue
        for x in tree.body:
            if isinstance(x,(ast.ClassDef,ast.FunctionDef)):
                defs[x.name]=x
    candidates=[x for x in ('UNetReconstruccion','UNet','UNet2D') if x in defs]
    if not candidates:
        return None
    names=set(candidates)
    for _ in range(20):
        found=set()
        for name in names:
            for sub in ast.walk(defs[name]):
                if isinstance(sub,ast.Name) and sub.id in defs:
                    found.add(sub.id)
        if found.issubset(names):
            break
        names.update(found)
    tree=ast.Module(body=[defs[n] for n in sorted(names)],type_ignores=[])
    ast.fix_missing_locations(tree)
    space={'np':np,'torch':torch,'nn':nn,'F':F}
    exec(compile(tree,str(path),'exec'),space)
    return space[candidates[0]],str(path),names


def encontrar_modelo(base):
    notebooks=sorted((base/'notebooks').rglob('*.ipynb'))
    notebooks.sort(key=lambda x:('lidc' not in x.name.lower(),'procesamiento' not in x.name.lower(),str(x)))
    for nb in notebooks:
        try:
            result=extraer_clases_y_funciones(nb)
            if result:
                return result
        except Exception:
            continue
    raise RuntimeError('No se encontró class UNetReconstruccion o UNet en notebooks; necesitas el archivo original del modelo')


def cargar_modelo():
    global _MODELO,_ORIGEN
    if _MODELO is not None:
        return _MODELO
    base=buscar_base()
    folder=base/'resultados_proyecto'/'deep_learning'
    ckpt=next((p for p in (folder/'unet_mejor.pt',folder/'unet_ultimo.pt') if p.exists()),None)
    if ckpt is None:
        raise FileNotFoundError('No encontré unet_mejor.pt ni unet_ultimo.pt en deep_learning')
    data=torch.load(str(ckpt),map_location='cpu',weights_only=True)
    weights=data.get('modelo',data.get('state_dict',data)) if isinstance(data,dict) else data
    if not isinstance(weights,dict):
        raise TypeError('El checkpoint no contiene un state_dict reconocible')
    model_class,nb,names=encontrar_modelo(base)
    trials=[((),{}),((),{'in_channels':2,'out_channels':1}),((),{'canales_entrada':2,'canales_salida':1}),((2,1),{})]
    errs=[]
    for args,kwargs in trials:
        try:
            model=model_class(*args,**kwargs)
            model.load_state_dict(weights,strict=True)
            model.eval()
            _MODELO=model
            _ORIGEN={'notebook':nb,'checkpoint':str(ckpt),'clases':sorted(names)}
            return _MODELO
        except Exception as exc:
            errs.append(repr(exc)[:250])
    raise RuntimeError('No se reprodujo la arquitectura del checkpoint; se omite inferencia DL. '+repr(errs))


def inferir(fbp, numero_proyecciones):
    model=cargar_modelo()
    arr=np.asarray(fbp,dtype=np.float32)
    if arr.ndim!=2 or arr.shape!=(512,512):
        raise ValueError('La U-Net original espera cortes 512x512')
    angular=np.full_like(arr,float(numero_proyecciones)/180.0)
    entrada=np.stack([np.clip(arr, 0.0, 1.0),angular],axis=0)[None]
    with torch.no_grad():
        y=model(torch.from_numpy(entrada))
    if isinstance(y,(tuple,list)):
        y=y[0]
    out=np.asarray(y.detach().cpu().numpy(),dtype=np.float32).squeeze()
    if out.shape!=(512,512) or not np.isfinite(out).all():
        raise ValueError('Salida U-Net no es una imagen 512x512 finita')
    return out * 2.0
