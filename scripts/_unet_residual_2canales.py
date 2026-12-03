import torch
from torch import nn
import torch.nn.functional as F
import numpy as np


class BloqueConv(nn.Module):
    def __init__(self, canales_entrada, canales_salida):
        super().__init__()
        self.bloque = nn.Sequential(
            nn.Conv2d(canales_entrada, canales_salida, kernel_size=3, padding=1),
            nn.GroupNorm(4, canales_salida),
            nn.ReLU(inplace=True),
            nn.Conv2d(canales_salida, canales_salida, kernel_size=3, padding=1),
            nn.GroupNorm(4, canales_salida),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.bloque(x)


class UNetReconstruccion(nn.Module):
    def __init__(self, canales_base=16):
        super().__init__()
        b = canales_base
        self.enc1 = BloqueConv(2, b)
        self.enc2 = BloqueConv(b, 2 * b)
        self.enc3 = BloqueConv(2 * b, 4 * b)
        self.centro = BloqueConv(4 * b, 8 * b)
        self.dec3 = BloqueConv(12 * b, 4 * b)
        self.dec2 = BloqueConv(6 * b, 2 * b)
        self.dec1 = BloqueConv(3 * b, b)
        self.salida = nn.Conv2d(b, 1, kernel_size=1)
        nn.init.zeros_(self.salida.weight)
        nn.init.zeros_(self.salida.bias)

    def forward(self, entrada):
        x1 = self.enc1(entrada)
        x2 = self.enc2(F.max_pool2d(x1, 2))
        x3 = self.enc3(F.max_pool2d(x2, 2))
        medio = self.centro(F.max_pool2d(x3, 2))
        y3 = self.dec3(torch.cat((F.interpolate(medio, size=x3.shape[-2:], mode='bilinear', align_corners=False), x3), dim=1))
        y2 = self.dec2(torch.cat((F.interpolate(y3, size=x2.shape[-2:], mode='bilinear', align_corners=False), x2), dim=1))
        y1 = self.dec1(torch.cat((F.interpolate(y2, size=x1.shape[-2:], mode='bilinear', align_corners=False), x1), dim=1))
        return entrada[:, :1] + self.salida(y1)


def construir_entrada(fbp, n):
    fbp = np.asarray(fbp, dtype=np.float32)
    if fbp.ndim != 2:
        raise ValueError('La FBP debe ser una matriz bidimensional')
    canal = np.full_like(fbp, float(n) / 180.0)
    return torch.from_numpy(np.stack((fbp, canal), axis=0)[None])


def cargar_modelo(checkpoint, dispositivo):
    guardado = torch.load(checkpoint, map_location=dispositivo, weights_only=True)
    if not isinstance(guardado, dict):
        raise TypeError('Checkpoint inválido')
    estado = next((guardado[k] for k in ('modelo', 'state_dict', 'model_state_dict') if k in guardado), guardado)
    modelo = UNetReconstruccion().to(dispositivo)
    modelo.load_state_dict(estado, strict=True)
    modelo.eval()
    return modelo
