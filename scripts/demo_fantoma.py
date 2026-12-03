import argparse
from pathlib import Path
import numpy as np
from skimage.data import shepp_logan_phantom
from skimage.transform import resize


def main():
    parser = argparse.ArgumentParser(description="Crear imagen sintética para demo")
    parser.add_argument("--salida", type=Path, default=Path("outputs/fantoma.npz"))
    parser.add_argument("--lado", type=int, default=128)
    args = parser.parse_args()
    if args.lado < 32 or args.lado % 8:
        raise ValueError("El lado del fantoma debe ser >=32 y múltiplo de 8")
    referencia = resize(shepp_logan_phantom(), (args.lado, args.lado), preserve_range=True, anti_aliasing=True).astype(np.float32)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.salida, referencia=np.clip(referencia, 0, 1))
    print(f"Fantoma guardado en {args.salida}")


if __name__ == "__main__":
    main()
