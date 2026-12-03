import importlib
import platform
import sys


def main():
    print('Python:', sys.version.split()[0])
    print('Sistema:', platform.platform())
    for nombre in ('numpy', 'pandas', 'scipy', 'skimage', 'pydicom', 'matplotlib', 'torch', 'astra'):
        try:
            modulo = importlib.import_module(nombre)
            print(nombre, getattr(modulo, '__version__', 'instalado'))
        except ImportError:
            print(nombre, 'NO INSTALADO')
    try:
        import torch
        print('CUDA:', torch.cuda.is_available())
    except ImportError:
        pass


if __name__ == '__main__':
    main()
