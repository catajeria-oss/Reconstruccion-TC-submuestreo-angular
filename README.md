# Reconstrucción de TC bajo submuestreo angular: FBP, CS-TV y U-Net

**Proyecto de magíster — Procesamiento Digital de Imágenes Médicas**

Este repositorio documenta el estudio de reconstrucción de tomografía computarizada (TC) torácica bajo **submuestreo angular simulado**, con énfasis en la similitud anatómica y en regiones que contienen nódulos pulmonares. Se comparan la retroproyección filtrada (**FBP**), reconstrucción iterativa con regularización por variación total (**CS-TV**) y una red convolucional **U-Net**. Se analizan PSNR, SSIM y, de forma complementaria, MAE.

**Resultado de la evaluación piloto:** CS-TV presentó el mayor PSNR y SSIM local promedio dentro de las ROI de nódulos en los 13 niveles originales para nueve pacientes. La selección es experimental y no equivale a validación clínica o capacidad diagnóstica certificada.

## Organización

```text
src/
    preprocesamiento.py      DICOM, HU, ventana pulmonar y normalización
    fbp.py                  Geometría Radon paralela, sinograma y FBP Ram-Lak
    cs_tv.py                Reconstrucción iterativa regularizada por TV
    unet.py                 Arquitectura U-Net condicional, entrenamiento e inferencia
    metricas.py             PSNR, SSIM y MAE
scripts/
    demo_fantoma.py         Prueba sin descargar TCIA
    preparar_dataset.py     Prepara pares FBP/referencia desde manifiesto CSV
config/
    experimento.json        Parámetros y alcance experimental
legacy/
    ...                     Código histórico de los análisis presentados
    README.md               Dependencias externas y advertencias
    data/README.md          Cómo descargar LIDC-IDRI
    tests/test_modulos.py   Comprobaciones rápidas
requirements.txt
requirements-astra.txt
GUIA_GITHUB_WINDOWS.md
```

## Requisitos

- Python **3.11**, 64 bits (también pueden funcionar versiones posteriores con paquetes compatibles).
- NumPy, SciPy, scikit-image, pydicom, pandas, PyTorch, matplotlib, Pillow e imageio.
- Para replicar la **FBP empleada en los experimentos**, instalar ASTRA Toolbox con soporte de geometría paralela 2D. La demostración pública ofrece `skimage` como alternativa, **pero no es el mismo backend ni produce exactamente los valores históricos**.
- Para inferir con la **U-Net histórica**, se necesita el notebook con su clase original y los pesos entrenados locales. **La U-Net independiente de `src/unet.py` es una implementación reproducible nueva y NO debe presentarse como el checkpoint original**.

### Instalación en Windows / PowerShell

```powershell
cd "C:\ruta\donde\descomprimiste\reconstruccion_tc_submuestreo_github"
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Para ASTRA, consulta [las instrucciones oficiales](https://astra-toolbox.com/docs/install.html). Según la distribución, puede instalarse con `pip install astra-toolbox` o con `conda install -c conda-forge astra-toolbox` en un entorno Conda compatible. **ASTRA no está incluido en este ZIP**. Comprobarlo así:

```powershell
.\.venv\Scripts\python.exe -c "import astra; print('ASTRA instalado:', astra.__version__)"
```

## Ejecución rápida sin dataset (recomendado al revisar el repositorio)

Desde la raíz del proyecto:

```powershell
.\.venv\Scripts\python.exe -m scripts.demo_fantoma --salida outputs/fantoma.npz --lado 128
.\.venv\Scripts\python.exe -m src.fbp --entrada outputs/fantoma.npz --proyecciones 40 --backend skimage --salida outputs/fbp_fantoma_40.npz
.\.venv\Scripts\python.exe -m src.metricas --entrada outputs/fbp_fantoma_40.npz --csv outputs/metricas_fbp_40.csv
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Este *smoke test* demuestra la simulación y comparación de imágenes, sin información clínica ni pesos entrenados. Para aplicar **FBP con ASTRA** sobre el fantoma (una vez instalado):

```powershell
.\.venv\Scripts\python.exe -m src.fbp --entrada outputs/fantoma.npz --proyecciones 40 --backend astra --salida outputs/fbp_astra_40.npz
```

Y reconstrucción **CS-TV modular** a partir de ese mismo sinograma ASTRA:

```powershell
.\.venv\Scripts\python.exe -m src.cs_tv --entrada outputs/fbp_astra_40.npz --lambda-tv 0.000005 --iteraciones 40 --salida outputs/cs_tv_40.npz
.\.venv\Scripts\python.exe -m src.metricas --entrada outputs/cs_tv_40.npz --csv outputs/metricas_cs_40.csv
```

**Advertencia metodológica:** `src.cs_tv` es una implementación modular del objetivo de ajuste de datos + TV suavizada, basada en el motor auxiliar del proyecto; **no reproduce por identidad de código el solucionador histórico**, que se recuperaba del notebook original (documentado en `legacy/README.md`). Sus resultados no deben mezclarse con las cifras publicadas en el PPT.

## Datos reales: un corte DICOM y niveles angulares

Descarga LIDC-IDRI siguiendo [`data/README.md`](data/README.md). Para reconstruir un corte (sin incluir el archivo en Git):

```powershell
.\.venv\Scripts\python.exe -m src.preprocesamiento --dicom "C:\ruta\a\un_corte.dcm" --salida outputs/corte.npz
.\.venv\Scripts\python.exe -m src.fbp --entrada outputs/corte.npz --proyecciones 40 --backend astra --salida outputs/fbp_40.npz
.\.venv\Scripts\python.exe -m src.cs_tv --entrada outputs/fbp_40.npz --salida outputs/cs_40.npz
```

Para preparar varios pares de imágenes manteniendo las **particiones por paciente** a partir de `dataset_experimental.csv` (columnas `PatientID`, `SOPInstanceUID`, `archivo`, `particion`):

```powershell
.\.venv\Scripts\python.exe -m scripts.preparar_dataset --manifest "C:\ruta\resultados_proyecto\dataset_experimental.csv" --base-datos "C:\ruta\dataset" --salida outputs/pares --backend astra --vistas 10 40 90 180 --max-cortes-por-particion 1
```

El script verifica que ningún `PatientID` figure simultáneamente en distintas particiones. Para la ejecución completa, cambiar `--max-cortes-por-particion 1` por `0` solo cuando el piloto termine correctamente. Este paso puede requerir mucho cómputo.

## U-Net modular: entrenamiento nuevo e inferencia

`src/unet.py` implementa un **modelo condicional propio y reproducible**: recibe una FBP recortada a `[0,1]` y un segundo canal constante `n/180`. No carga directamente el checkpoint histórico.

Los archivos de `outputs/pares/` se separan en `train/`, `val/` y `test/`. Tras verificar que train y val no comparten pacientes:

```powershell
.\.venv\Scripts\python.exe -m src.unet entrenar --train-dir outputs/pares/train --val-dir outputs/pares/val --checkpoint outputs/unet_nueva.pt --epocas 5 --batch 1
.\.venv\Scripts\python.exe -m src.unet inferir --entrada outputs/pares/test/ARCHIVO_NPZ_REAL.npz --checkpoint outputs/unet_nueva.pt --salida outputs/unet_prediccion.npz
.\.venv\Scripts\python.exe -m src.metricas --entrada outputs/unet_prediccion.npz --csv outputs/metricas_unet.csv
```

`ARCHIVO_NPZ_REAL.npz` es un marcador: reemplazarlo por el nombre real de un archivo generado. Para reproducir la inferencia del **modelo histórico**, consultar `legacy/README.md` y aportar localmente el checkpoint y notebook del proyecto original.

## Parámetros utilizados en los experimentos originales

- HU = píxel × RescaleSlope + RescaleIntercept.
- Recorte a `[-1000, 1000] HU` seguido de normalización a `[0, 1]`.
- Ventana pulmonar visual: centro −600 HU, ancho 1500 HU.
- Geometría 2D paralela simulada, ángulos uniformes en `[0, π)`, `ceil(sqrt(2) × 512)` detectores, separación de 1 px.
- FBP con filtro **Ram-Lak** en ASTRA CPU.
- Niveles originales: **10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 120, 150, 180**.
- Extensión de 9 pacientes de prueba: **240, 360, 540, 720 y 900** vistas adicionales.
- Validación global histórica: **152 cortes × 13 niveles**; estudio piloto ampliado: **9 pacientes × 18 niveles**.
- Las métricas históricas de CS-TV y U-Net con escala `×0,5` se consideran **provisionales por procedencia** y están separadas del nuevo código modular.

## Limitaciones e integridad científica

1. La simulación de menos vistas **no calcula reducción efectiva de dosis clínica** ni reproduce por sí sola un escáner físico.
2. PSNR/SSIM en imagen completa o ROI **no prueban capacidad diagnóstica**, detección ni segmentación correcta de nódulos.
3. Los tamaños de ROI proceden de anotaciones 2D y no representan automáticamente el diámetro 3D de cada nódulo.
4. La inferencia histórica de U-Net registró **17/20 controles** dentro del umbral de reproducibilidad; las tres discrepancias restantes deben resolverse antes de afirmar reproducción exacta.
5. Para vistas mayores que 180, la U-Net histórica opera **fuera del rango de entrenamiento**, por lo que esos resultados son exploratorios.
6. La escala histórica de algunos archivos NPZ no se ha verificado exhaustivamente; no seleccionar ajustes de escala optimizando retrospectivamente el SSIM.
7. La comparación final se sustenta en evidencia experimental con tamaño de muestra limitado; CS-TV tiene mayor costo de cómputo y la generalización debe estudiarse.

## Uso de datos y cita

Colección: [LIDC-IDRI, The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/lidc-idri/). Citar a Armato *et al.* (2011), *Medical Physics* 38(2), 915–931, y seguir las recomendaciones de TCIA.

El repositorio contiene **código, configuración e instrucciones**. No incluye datos DICOM, resultados de pacientes, PDFs clínicos, identificadores personales de estudiantes, checkpoints ni otros archivos pesados. Los archivos ignorados se enumeran en `.gitignore`.
