import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

from src.preprocesamiento import leer_dicom, normalizar_hu
from src.fbp import ejecutar, niveles_originales


PARTICIONES = {
    "train": "train", "entrenamiento": "train", "training": "train",
    "val": "val", "validacion": "val", "validación": "val", "validation": "val",
    "test": "test", "prueba": "test", "testing": "test",
}


def resolver_archivo(nombre, base):
    archivo = Path(str(nombre))
    opciones = [archivo, base / archivo, base / "resultados_proyecto" / archivo, base / "data" / archivo]
    return next((ruta for ruta in opciones if ruta.is_file()), None)


def preparar(manifest, base, salida, max_cortes, backend, vistas):
    tabla = pd.read_csv(manifest, dtype=str, low_memory=False)
    columnas = {"PatientID", "SOPInstanceUID", "archivo", "particion"}
    if not columnas.issubset(tabla):
        raise ValueError(f"Al manifiesto le faltan columnas: {sorted(columnas - set(tabla.columns))}")
    tabla = tabla.dropna(subset=list(columnas)).copy()
    tabla["grupo"] = tabla["particion"].str.strip().str.lower().map(PARTICIONES)
    if tabla["grupo"].isna().any():
        raise ValueError("El CSV contiene nombres de partición no reconocidos")
    duplicados = tabla.groupby("PatientID")["grupo"].nunique()
    if (duplicados > 1).any():
        raise ValueError("El mismo PatientID aparece en varias particiones; revisar fuga de datos")
    tabla = tabla.drop_duplicates(subset=["SOPInstanceUID"]).sort_values(["grupo", "PatientID", "SOPInstanceUID"])
    grupos = {nombre: tabla.loc[tabla["grupo"] == nombre] for nombre in ("train", "val", "test")}
    filas = []
    for nombre_grupo, subset in grupos.items():
        if max_cortes > 0:
            subset = subset.head(max_cortes)
        for _, row in subset.iterrows():
            fuente = resolver_archivo(row["archivo"], base)
            if fuente is None:
                print(f"No se encontró el DICOM indicado para {row['SOPInstanceUID']}")
                continue
            try:
                import pydicom
                d = pydicom.dcmread(str(fuente), stop_before_pixels=True)
                if str(getattr(d, "SOPInstanceUID", "")) != str(row["SOPInstanceUID"]):
                    raise ValueError("La ruta apunta a un UID distinto")
                ref = normalizar_hu(leer_dicom(fuente))
                for n in vistas:
                    sino, fbp = ejecutar(ref, n, backend)
                    etiqueta = hashlib.sha256(str(row["SOPInstanceUID"]).encode()).hexdigest()[:16]
                    destino = salida / nombre_grupo / f"corte_{etiqueta}_n{n:04d}.npz"
                    destino.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(destino, referencia=ref, FBP=fbp, n_proyecciones=n, backend=backend)
                    filas.append({"particion": nombre_grupo, "vistas": n, "archivo": str(destino)})
                    print(f"{nombre_grupo} · {n} vistas · {destino.name}")
            except Exception as exc:
                print(f"No se pudo procesar {row['SOPInstanceUID']}: {exc}")
    print(f"Pares FBP generados: {len(filas)}")


def main():
    p = argparse.ArgumentParser(description="Preparar dataset pareado para entrenamiento U-Net o validación")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--base-datos", type=Path, required=True)
    p.add_argument("--salida", type=Path, default=Path("outputs/pares"))
    p.add_argument("--max-cortes-por-particion", type=int, default=1)
    p.add_argument("--backend", choices=["astra", "skimage"], default="astra")
    p.add_argument("--vistas", nargs="+", type=int, default=[10, 40, 90, 180])
    args = p.parse_args()
    preparar(args.manifest, args.base_datos, args.salida, args.max_cortes_por_particion, args.backend, args.vistas)


if __name__ == "__main__":
    main()
