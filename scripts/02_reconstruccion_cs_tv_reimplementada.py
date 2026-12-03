import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from _comun_experimentos_tc import elegir_rango, npz_escalar, calcular_metricas


def tv_gradiente(imagen, epsilon):
    dx = np.diff(imagen, axis=1, append=imagen[:, -1:])
    dy = np.diff(imagen, axis=0, append=imagen[-1:, :])
    magnitud = np.sqrt(dx * dx + dy * dy + epsilon * epsilon)
    qx = dx / magnitud
    qy = dy / magnitud
    gradiente = np.zeros_like(imagen)
    gradiente[:, :-1] -= qx[:, :-1]
    gradiente[:, 1:] += qx[:, :-1]
    gradiente[:-1, :] -= qy[:-1, :]
    gradiente[1:, :] += qy[:-1, :]
    return float(magnitud.sum()), gradiente


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--entrada', type=Path, required=True)
    parser.add_argument('--salida', type=Path, required=True)
    parser.add_argument('--lambda-tv', type=float, default=3e-4)
    parser.add_argument('--epsilon-tv', type=float, default=0.005)
    parser.add_argument('--iteraciones', type=int, default=100)
    parser.add_argument('--data-range', type=float)
    args = parser.parse_args()
    try:
        import astra
    except ImportError as exc:
        raise SystemExit('Se necesita ASTRA Toolbox para esta reimplementación CS+TV') from exc
    with np.load(args.entrada, allow_pickle=False) as datos:
        ref = np.asarray(datos['referencia'], dtype=np.float32)
        fbp = np.asarray(datos['FBP'], dtype=np.float32) if 'FBP' in datos.files else None
        n = int(npz_escalar(datos, 'n_proyecciones'))
        paciente = str(npz_escalar(datos, 'PatientID', ''))
        sop = str(npz_escalar(datos, 'SOPInstanceUID', ''))
        rango = elegir_rango(datos, args.data_range)
    if ref.ndim != 2 or ref.shape[0] != ref.shape[1]:
        raise ValueError('CS requiere referencia cuadrada 2D')
    N = ref.shape[0]
    theta = np.linspace(0.0, np.pi, n, endpoint=False)
    n_detectores = int(np.ceil(np.sqrt(2) * N))
    vol = astra.create_vol_geom(N, N)
    proj = astra.create_proj_geom('parallel', 1.0, n_detectores, theta)
    ident = astra.create_projector('linear', proj, vol)
    try:
        operador = astra.OpTomo(ident)
        sinograma = np.asarray(operador * ref.ravel(), dtype=np.float64)
        escala = max(float(np.linalg.norm(sinograma)), 1.0)
        x0 = np.clip(fbp, 0, rango).ravel().astype(np.float64) if fbp is not None else np.zeros(N * N, np.float64)

        def objetivo(vector):
            imagen = vector.reshape(N, N)
            residuo = np.asarray(operador * vector.astype(np.float32), dtype=np.float64) - sinograma
            error = 0.5 * float(np.dot(residuo, residuo)) / (escala ** 2)
            grad_error = np.asarray(operador.T * residuo.astype(np.float32), dtype=np.float64) / (escala ** 2)
            tv, grad_tv = tv_gradiente(imagen, args.epsilon_tv)
            return error + args.lambda_tv * tv, grad_error + args.lambda_tv * grad_tv.ravel()

        resultado = minimize(objetivo, x0, method='L-BFGS-B', jac=True, bounds=[(0.0, rango)] * (N * N),
                             options=dict(maxiter=args.iteraciones, ftol=1e-9, gtol=1e-6, maxls=20))
        reconstruccion = resultado.x.reshape(N, N).astype(np.float32)
    finally:
        astra.projector.delete(ident)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.salida, referencia=ref, CS=reconstruccion, n_proyecciones=n,
                        PatientID=paciente, SOPInstanceUID=sop, data_range=rango,
                        lambda_tv=args.lambda_tv, epsilon_tv=args.epsilon_tv,
                        iteraciones=int(resultado.nit), optimizacion_exitosa=bool(resultado.success),
                        motor='reimplementacion_astra_lbfgsb_tv')
    print('Métricas:', calcular_metricas(ref, reconstruccion, rango))
    print('Optimización:', resultado.message)
    print('Archivo:', args.salida)


if __name__ == '__main__':
    main()
