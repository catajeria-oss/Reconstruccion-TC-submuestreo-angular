import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from _unet_residual_2canales import UNetReconstruccion
from _comun_experimentos_tc import elegir_rango, npz_escalar


class ParesNPZ(Dataset):
    def __init__(self, tabla, base):
        self.tabla = tabla.reset_index(drop=True)
        self.base = Path(base)

    def __len__(self):
        return len(self.tabla)

    def __getitem__(self, indice):
        fila = self.tabla.iloc[indice]
        ruta = Path(str(fila['ruta_npz']))
        if not ruta.is_absolute():
            ruta = self.base / ruta
        with np.load(ruta, allow_pickle=False) as datos:
            ref = np.asarray(datos['referencia'], dtype=np.float32)
            fbp = np.asarray(datos['FBP'], dtype=np.float32)
            n = int(npz_escalar(datos, 'n_proyecciones'))
            elegir_rango(datos, None)
        if ref.shape != fbp.shape or ref.ndim != 2:
            raise ValueError('Par inválido en ' + str(ruta))
        entrada = np.stack((fbp, np.full_like(fbp, float(n) / 180.0)), axis=0)
        return torch.from_numpy(entrada), torch.from_numpy(ref[None])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--salida', type=Path, required=True)
    parser.add_argument('--epocas', type=int, default=10)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    tabla = pd.read_csv(args.manifest)
    requeridas = {'ruta_npz', 'PatientID', 'split'}
    if not requeridas.issubset(tabla.columns):
        raise ValueError(f'Columnas requeridas: {sorted(requeridas)}')
    train = tabla[tabla.split == 'train']
    val = tabla[tabla.split == 'val']
    if train.empty or val.empty:
        raise ValueError('Se necesitan train y val no vacíos')
    if set(train.PatientID) & set(val.PatientID):
        raise ValueError('Fuga de datos: hay pacientes compartidos entre train y val')
    if tabla['ruta_npz'].duplicated().any():
        raise ValueError('El manifiesto contiene rutas NPZ duplicadas')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.salida.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lote_train = DataLoader(ParesNPZ(train, args.manifest.parent), batch_size=args.batch, shuffle=True, num_workers=0)
    lote_val = DataLoader(ParesNPZ(val, args.manifest.parent), batch_size=args.batch, shuffle=False, num_workers=0)
    modelo = UNetReconstruccion().to(dispositivo)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=1e-4)
    criterio = nn.L1Loss()
    mejor = float('inf')
    historial = []
    for epoca in range(1, args.epocas + 1):
        modelo.train()
        errores_train = []
        for entrada, objetivo in lote_train:
            optimizador.zero_grad()
            loss = criterio(modelo(entrada.to(dispositivo)), objetivo.to(dispositivo))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optimizador.step()
            errores_train.append(float(loss.item()))
        modelo.eval()
        errores_val = []
        with torch.no_grad():
            for entrada, objetivo in lote_val:
                errores_val.append(float(criterio(modelo(entrada.to(dispositivo)), objetivo.to(dispositivo)).item()))
        loss_train = float(np.mean(errores_train))
        loss_val = float(np.mean(errores_val))
        historial.append(dict(epoca=epoca, L1_train=loss_train, L1_val=loss_val))
        print(f'Época {epoca}: train={loss_train:.6f}, val={loss_val:.6f}')
        if loss_val < mejor:
            mejor = loss_val
            torch.save({'modelo': modelo.state_dict(), 'epoca': epoca, 'tipo': 'reentrenamiento_independiente'}, args.salida / 'unet_reentrenada_mejor.pt')
    pd.DataFrame(historial).to_csv(args.salida / 'historial_unet.csv', index=False)


if __name__ == '__main__':
    main()
