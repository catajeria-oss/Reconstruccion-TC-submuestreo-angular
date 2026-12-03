import argparse
import math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize


def tv_y_gradiente(imagen, epsilon=0.005):
    x = np.asarray(imagen, dtype=np.float64)
    dx = np.zeros_like(x)
    dy = np.zeros_like(x)
    dx[:, :-1] = x[:, 1:] - x[:, :-1]
    dy[:-1, :] = x[1:, :] - x[:-1, :]
    den = np.sqrt(dx * dx + dy * dy + epsilon * epsilon)
    gx, gy = dx / den, dy / den
    g = np.zeros_like(x)
    g[:, :-1] -= gx[:, :-1]
    g[:, 1:] += gx[:, :-1]
    g[:-1, :] -= gy[:-1, :]
    g[1:, :] += gy[:-1, :]
    return float(den.sum()), g


def resolver_astra(sinograma, fbp, n_vistas, lambda_tv=0.000005, iteraciones=40):
    import astra
    fbp = np.asarray(fbp, dtype=np.float32)
    sino = np.asarray(sinograma, dtype=np.float32)
    if fbp.ndim != 2 or fbp.shape[0] != fbp.shape[1]:
        raise ValueError("Se espera una FBP 2D cuadrada")
    lado = fbp.shape[0]
    n_det = int(math.ceil(lado * math.sqrt(2)))
    if sino.shape != (n_vistas, n_det):
        raise ValueError(f"El sinograma ASTRA debería ser {(n_vistas, n_det)}")
    angulos = np.linspace(0, np.pi, n_vistas, endpoint=False).astype(np.float32)
    pg = astra.create_proj_geom("parallel", 1.0, n_det, angulos)
    vg = astra.create_vol_geom(lado, lado)
    pid = astra.create_projector("line", pg, vg)
    op = astra.OpTomo(pid)
    try:
        b = np.ascontiguousarray(sino.ravel(), dtype=np.float32)
        den = max(float(np.dot(b, b)), 1e-8)
        total_pix = lado * lado
        inicial = np.clip(fbp.astype(np.float64), 0, 1).ravel()

        def objetivo(flat):
            x = flat.reshape(lado, lado).astype(np.float32)
            residuo = np.asarray(op * x, dtype=np.float32).ravel() - b
            ajuste = 0.5 * float(np.dot(residuo, residuo)) / den
            grad_ajuste = np.asarray(op.T * residuo.reshape(n_vistas, n_det), dtype=np.float64).reshape(lado, lado) / den
            tv, grad_tv = tv_y_gradiente(x)
            costo = ajuste + lambda_tv * tv / total_pix
            grad = grad_ajuste + lambda_tv * grad_tv / total_pix
            return costo, grad.ravel()

        opt = minimize(objetivo, inicial, jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * total_pix, options={"maxiter":iteraciones,"maxcor":4})
        return opt.x.reshape(lado, lado).astype(np.float32)
    finally:
        astra.projector.delete(pid)


def main():
    parser = argparse.ArgumentParser(description="Reconstruir desde un sinograma ASTRA con TV")
    parser.add_argument("--entrada", required=True, type=Path)
    parser.add_argument("--salida", required=True, type=Path)
    parser.add_argument("--lambda-tv", type=float, default=0.000005)
    parser.add_argument("--iteraciones", type=int, default=40)
    args = parser.parse_args()
    with np.load(args.entrada, allow_pickle=False) as paquete:
        backend = str(np.asarray(paquete["backend"]).item()) if "backend" in paquete.files else "astra"
        if backend != "astra":
            raise ValueError("Esta versión CS-TV utiliza el operador ASTRA; la FBP de skimage es solo demostrativa")
        ref = np.asarray(paquete["referencia"], dtype=np.float32)
        fbp = np.asarray(paquete["FBP"], dtype=np.float32)
        sino = np.asarray(paquete["sinograma"], dtype=np.float32)
        n = int(np.asarray(paquete["n_proyecciones"]).item())
    cs = resolver_astra(sino, fbp, n, args.lambda_tv, args.iteraciones)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.salida, referencia=ref, FBP=fbp, CS_TV=cs, n_proyecciones=n, lambda_tv=args.lambda_tv, backend="astra")
    print(f"CS-TV guardada en: {args.salida}")


if __name__ == "__main__":
    main()
