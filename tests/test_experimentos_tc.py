import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from _comun_experimentos_tc import NIVELES_13, calcular_metricas, normalizar_hu, reconstruir_fbp


class PruebasExperimentos(unittest.TestCase):
    def test_niveles(self):
        self.assertEqual(len(NIVELES_13), 13)
        self.assertEqual(NIVELES_13[0], 10)
        self.assertEqual(NIVELES_13[-1], 180)

    def test_normalizacion(self):
        hu = np.array([-1000.0, 0.0, 3071.0], dtype=np.float32)
        x, rango = normalizar_hu(hu, 'atenuacion_4_071')
        np.testing.assert_allclose(x, [0.0, 1.0, 4.071], rtol=1e-6)
        self.assertEqual(rango, 4.071)
        y, rango2 = normalizar_hu(hu, 'escala_0_1')
        np.testing.assert_allclose(y, [0.0, 0.5, 1.0])
        self.assertEqual(rango2, 1.0)

    def test_fbp_y_metricas(self):
        xx, yy = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64))
        ref = ((xx ** 2 + yy ** 2) < 0.4).astype(np.float32)
        fbp, sino = reconstruir_fbp(ref, 30, 1.0)
        self.assertEqual(fbp.shape, ref.shape)
        self.assertEqual(sino.shape[1], 30)
        valores = calcular_metricas(ref, fbp, 1.0)
        self.assertTrue(np.isfinite(valores['SSIM']))
        self.assertGreater(valores['PSNR'], 5)

    def test_no_fabricar_metrica_sin_rango(self):
        from _comun_experimentos_tc import elegir_rango
        class ArchivoSinRango:
            files = []
        with self.assertRaises(ValueError):
            elegir_rango(ArchivoSinRango(), None)

    def test_unet_arquitectura(self):
        try:
            from _unet_residual_2canales import UNetReconstruccion
            import torch
        except ImportError:
            self.skipTest('PyTorch no instalado')
        modelo = UNetReconstruccion()
        self.assertEqual(sum(p.numel() for p in modelo.parameters()), 488561)
        with torch.no_grad():
            salida = modelo(torch.zeros(1, 2, 32, 32))
        self.assertEqual(tuple(salida.shape), (1, 1, 32, 32))


if __name__ == '__main__':
    unittest.main()
