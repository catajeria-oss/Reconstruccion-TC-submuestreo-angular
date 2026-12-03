import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class Bloque(nn.Module):
    def __init__(self, canales_entrada, canales_salida):
        super().__init__()
        self.red = nn.Sequential(
            nn.Conv2d(canales_entrada, canales_salida, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(canales_salida, canales_salida, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.red(x)


class UNetCondicional(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.enc1 = Bloque(2, base)
        self.enc2 = Bloque(base, base * 2)
        self.enc3 = Bloque(base * 2, base * 4)
        self.centro = Bloque(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.subida = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = Bloque(base * 12, base * 4)
        self.dec2 = Bloque(base * 6, base * 2)
        self.dec1 = Bloque(base * 3, base)
        self.final = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        import torch.nn.functional as F
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        centro = self.centro(self.pool(c))
        d = self.subida(centro)
        d = F.interpolate(d, size=c.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec3(torch.cat((d, c), dim=1))
        d = self.subida(d)
        d = F.interpolate(d, size=b.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec2(torch.cat((d, b), dim=1))
        d = self.subida(d)
        d = F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec1(torch.cat((d, a), dim=1))
        return self.final(d)


def preparar_entrada(fbp, n_vistas):
    arr = np.asarray(fbp, dtype=np.float32)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("La imagen FBP debe ser 2D y finita")
    canal = np.full_like(arr, float(n_vistas) / 180.0)
    return np.stack((np.clip(arr, 0, 1), canal), axis=0)


class ParesFBP(Dataset):
    def __init__(self, carpeta):
        self.rutas = sorted(Path(carpeta).rglob("*.npz"))
        if not self.rutas:
            raise FileNotFoundError(f"No hay archivos NPZ en {carpeta}")

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, indice):
        with np.load(self.rutas[indice], allow_pickle=False) as z:
            fbp = np.asarray(z["FBP"], dtype=np.float32)
            ref = np.asarray(z["referencia"], dtype=np.float32)
            n = int(np.asarray(z["n_proyecciones"]).item())
        if ref.shape != fbp.shape or not np.isfinite(ref).all():
            raise ValueError(f"Par no válido: {self.rutas[indice]}")
        return torch.from_numpy(preparar_entrada(fbp, n)), torch.from_numpy(ref.copy()[None])


def entrenar(train_dir, val_dir, salida, epocas, batch, tasa, base=16):
    torch.manual_seed(42)
    train = ParesFBP(train_dir)
    val = ParesFBP(val_dir)
    train_paths = {r.resolve() for r in train.rutas}
    val_paths = {r.resolve() for r in val.rutas}
    if train_paths & val_paths:
        raise ValueError("Entrenamiento y validación comparten archivos")
    model = UNetCondicional(base=base)
    opt = torch.optim.Adam(model.parameters(), lr=tasa)
    loader = DataLoader(train, batch_size=batch, shuffle=True, num_workers=0)
    validator = DataLoader(val, batch_size=batch, shuffle=False, num_workers=0)
    best = float("inf")
    for epoca in range(1, epocas + 1):
        model.train()
        suma = 0.0
        for entradas, objetivos in loader:
            opt.zero_grad(set_to_none=True)
            pred = model(entradas)
            loss = torch.mean((pred - objetivos) ** 2)
            loss.backward()
            opt.step()
            suma += float(loss.item()) * entradas.shape[0]
        model.eval()
        total_val = 0.0
        with torch.no_grad():
            for entradas, objetivos in validator:
                pred = model(entradas)
                total_val += float(torch.mean((pred - objetivos) ** 2).item()) * entradas.shape[0]
        prom_val = total_val / len(val)
        print(f"Época {epoca}/{epocas} | MSE train={suma/len(train):.6f} | val={prom_val:.6f}")
        if prom_val < best:
            best = prom_val
            destino = Path(salida)
            destino.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "base_channels":base, "val_mse":best, "arquitectura":"UNetCondicional_v1"}, destino)
    print(f"Checkpoint nuevo guardado en: {salida}")


def inferir(fbp, n_vistas, checkpoint):
    paquete = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    if paquete.get("arquitectura") != "UNetCondicional_v1":
        raise ValueError("Checkpoint incompatible. Para el modelo histórico usa legacy/adaptador_unet_original.py")
    model = UNetCondicional(base=int(paquete["base_channels"]))
    model.load_state_dict(paquete["state_dict"], strict=True)
    model.eval()
    tensor = torch.from_numpy(preparar_entrada(fbp, n_vistas))[None]
    with torch.no_grad():
        salida = model(tensor).squeeze().numpy()
    return np.asarray(salida, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Entrenamiento nuevo o inferencia U-Net condicional")
    subs = parser.add_subparsers(dest="modo", required=True)
    p_train = subs.add_parser("entrenar")
    p_train.add_argument("--train-dir", type=Path, required=True)
    p_train.add_argument("--val-dir", type=Path, required=True)
    p_train.add_argument("--checkpoint", type=Path, required=True)
    p_train.add_argument("--epocas", type=int, default=5)
    p_train.add_argument("--batch", type=int, default=1)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--base", type=int, default=16)
    p_inf = subs.add_parser("inferir")
    p_inf.add_argument("--entrada", type=Path, required=True)
    p_inf.add_argument("--checkpoint", type=Path, required=True)
    p_inf.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    if args.modo == "entrenar":
        entrenar(args.train_dir, args.val_dir, args.checkpoint, args.epocas, args.batch, args.lr, args.base)
    else:
        with np.load(args.entrada, allow_pickle=False) as data:
            fbp = np.asarray(data["FBP"], dtype=np.float32)
            ref = np.asarray(data["referencia"], dtype=np.float32)
            n_vistas = int(np.asarray(data["n_proyecciones"]).item())
        salida = inferir(fbp, n_vistas, args.checkpoint)
        args.salida.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.salida, referencia=ref, FBP=fbp, U_Net=salida, n_proyecciones=n_vistas)
        print(f"Inferencia guardada en: {args.salida}")


if __name__ == "__main__":
    main()
