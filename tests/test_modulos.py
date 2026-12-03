import unittest
import numpy as np
from src.preprocesamiento import normalizar_hu, ventana_hu
from src.cs_tv import tv_y_gradiente
from src.fbp import ejecutar
from src.metricas import calcular
from src.unet import UNetCondicional, preparar_entrada


class Comprobaciones(unittest.TestCase):
    def test_normalizacion(self):
        valores = normalizar_hu(np.array([-1200, -1000, 0, 1000, 2000]))
        np.testing.assert_allclose(valores, [0, 0, .5, 1, 1])
        self.assertTrue(np.all((ventana_hu(np.zeros((8,8))) >= 0) & (ventana_hu(np.zeros((8,8))) <= 1)))

    def test_tv_gradiente(self):
        arr = np.random.default_rng(3).uniform(.1,.9,(8,8))
        valor, gradiente = tv_y_gradiente(arr)
        i,j = 3,4
        delta = 1e-5
        suma = arr.copy()
        resta = arr.copy()
        suma[i,j] += delta
        resta[i,j] -= delta
        numerica = (tv_y_gradiente(suma)[0]-tv_y_gradiente(resta)[0])/(2*delta)
        self.assertAlmostEqual(gradiente[i,j], numerica, places=4)
        self.assertGreater(valor, 0)

    def test_fbp_demo(self):
        from skimage.data import shepp_logan_phantom
        from skimage.transform import resize
        arr = resize(shepp_logan_phantom(), (64,64), preserve_range=True).astype(np.float32)
        sino, recon = ejecutar(arr, 40, "skimage")
        self.assertEqual(sino.shape[0], 40)
        self.assertEqual(recon.shape, arr.shape)
        self.assertTrue(np.isfinite(recon).all())
        self.assertGreater(calcular(arr, recon)["SSIM"], .1)

    def test_unet_entrada_y_salida(self):
        import torch
        torch.set_num_threads(1)
        x = preparar_entrada(np.ones((32,32),dtype=np.float32)*.5,40)
        self.assertEqual(x.shape,(2,32,32))
        self.assertAlmostEqual(float(x[1,0,0]),40/180,places=6)
        net = UNetCondicional(base=4)
        with torch.no_grad():
            out = net(torch.from_numpy(x[None]))
        self.assertEqual(tuple(out.shape),(1,1,32,32))


if __name__ == "__main__":
    unittest.main()
