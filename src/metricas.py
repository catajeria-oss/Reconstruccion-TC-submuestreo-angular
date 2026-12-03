import argparse
import csv
from pathlib import Path
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def calcular(referencia, reconstruccion):
    ref = np.asarray(referencia, dtype=np.float32)
    rec = np.asarray(reconstruccion, dtype=np.float32)
    if ref.ndim != 2 or ref.shape != rec.shape or min(ref.shape) < 7 or not np.isfinite(ref).all() or not np.isfinite(rec).all():
        raise ValueError("Métricas requieren imágenes 2D finitas, de igual forma y tamaño >=7")
    return {
        "PSNR_dB": float(peak_signal_noise_ratio(ref, rec, data_range=1.0)),
        "SSIM": float(structural_similarity(ref, rec, data_range=1.0)),
        "MAE": float(np.mean(np.abs(ref - rec))),
    }


def main():
    parser = argparse.ArgumentParser(description="Calcular PSNR/SSIM/MAE para un NPZ")
    parser.add_argument("--entrada", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    registros = []
    with np.load(args.entrada, allow_pickle=False) as z:
        ref = np.asarray(z["referencia"], dtype=np.float32)
        n = int(np.asarray(z["n_proyecciones"]).item())
        for nombre in ("FBP", "CS_TV", "U_Net", "CS-TV", "U-Net"):
            if nombre in z.files:
                registros.append({"metodo": nombre, "proyecciones": n, **calcular(ref, z[nombre])})
    if not registros:
        raise ValueError("No se encontraron reconstrucciones para evaluar en el NPZ")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as file:
        escritor = csv.DictWriter(file, fieldnames=list(registros[0]))
        escritor.writeheader()
        escritor.writerows(registros)
    for registro in registros:
        print(registro)


if __name__ == "__main__":
    main()
