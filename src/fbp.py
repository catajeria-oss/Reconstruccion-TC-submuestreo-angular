import argparse
import math
from pathlib import Path
import numpy as np


def niveles_originales():
    return (10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 120, 150, 180)


def niveles_extendidos():
    return (240, 360, 540, 720, 900)


def proyecciones_astra(imagen, n_vistas, espaciado_detector=1.0):
    import astra
    ref = np.ascontiguousarray(np.asarray(imagen, dtype=np.float32))
    if ref.ndim != 2 or ref.shape[0] != ref.shape[1]:
        raise ValueError("ASTRA requiere un corte cuadrado bidimensional")
    lado = ref.shape[0]
    n_detectores = int(math.ceil(lado * math.sqrt(2)))
    angulos = np.linspace(0, np.pi, n_vistas, endpoint=False).astype(np.float32)
    proy_geom = astra.create_proj_geom("parallel", float(espaciado_detector), n_detectores, angulos)
    vol_geom = astra.create_vol_geom(lado, lado)
    projector_id = astra.create_projector("line", proy_geom, vol_geom)
    operador = astra.OpTomo(projector_id)
    sinograma = np.asarray(operador * ref, dtype=np.float32).reshape(n_vistas, n_detectores)
    return sinograma, proy_geom, vol_geom, projector_id, operador


def reconstruir_fbp_astra(sinograma, proy_geom, vol_geom, projector_id):
    import astra
    sid = rid = algoritmo_id = None
    try:
        sid = astra.data2d.create("-sino", proy_geom, sinograma)
        rid = astra.data2d.create("-vol", vol_geom)
        cfg = astra.astra_dict("FBP")
        cfg["ProjectorId"] = projector_id
        cfg["ProjectionDataId"] = sid
        cfg["ReconstructionDataId"] = rid
        cfg["option"] = {"FilterType": "ram-lak"}
        algoritmo_id = astra.algorithm.create(cfg)
        astra.algorithm.run(algoritmo_id)
        return np.asarray(astra.data2d.get(rid), dtype=np.float32).copy()
    finally:
        if algoritmo_id is not None:
            astra.algorithm.delete(algoritmo_id)
        if rid is not None:
            astra.data2d.delete(rid)
        if sid is not None:
            astra.data2d.delete(sid)


def obtener_fbp_astra(referencia, n_vistas):
    import astra
    sino, pg, vg, pid, op = proyecciones_astra(referencia, n_vistas)
    try:
        recon = reconstruir_fbp_astra(sino, pg, vg, pid)
    finally:
        astra.projector.delete(pid)
    return sino, recon


def obtener_fbp_skimage(referencia, n_vistas):
    from skimage.transform import radon, iradon
    ref = np.asarray(referencia, dtype=np.float32)
    angulos = np.linspace(0, 180.0, n_vistas, endpoint=False)
    sino = radon(ref, theta=angulos, circle=False)
    recon = iradon(sino, theta=angulos, filter_name="ramp", circle=False, output_size=ref.shape[0])
    return sino.T.astype(np.float32), np.asarray(recon, dtype=np.float32)


def ejecutar(referencia, n_vistas, backend="astra"):
    if not isinstance(n_vistas, int) or n_vistas < 2:
        raise ValueError("Se requieren al menos dos vistas")
    if backend == "astra":
        return obtener_fbp_astra(referencia, n_vistas)
    if backend == "skimage":
        return obtener_fbp_skimage(referencia, n_vistas)
    raise ValueError("Backend desconocido")


def main():
    parser = argparse.ArgumentParser(description="Simular sinograma y reconstrucción FBP")
    parser.add_argument("--entrada", required=True, type=Path)
    parser.add_argument("--salida", required=True, type=Path)
    parser.add_argument("--proyecciones", type=int, default=40)
    parser.add_argument("--backend", choices=["astra", "skimage"], default="astra")
    args = parser.parse_args()
    with np.load(args.entrada, allow_pickle=False) as paquete:
        referencia = np.asarray(paquete["referencia"], dtype=np.float32)
    sino, fbp = ejecutar(referencia, args.proyecciones, args.backend)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.salida, referencia=referencia, FBP=fbp, sinograma=sino, n_proyecciones=args.proyecciones, backend=args.backend)
    print(f"FBP generada en: {args.salida}")


if __name__ == "__main__":
    main()
