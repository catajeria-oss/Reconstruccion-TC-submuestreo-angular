# Códigos complementarios para Reconstrucción TC bajo submuestreo angular

Este paquete **se agrega** al repositorio `Reconstruccion-TC-submuestreo-angular`. No sustituye los módulos `src/` ni los cuatro notebooks ya publicados.

## Qué aporta

| Archivo | Función | Procedencia y alcance |
|---|---|---|
| `scripts/_comun_experimentos_tc.py` | DICOM, HU, normalización, Radon/FBP y métricas | Implementación independiente, autocontenida |
| `scripts/_unet_residual_2canales.py` | U-Net residual 2 canales, 488.561 parámetros | Definición alineada con notebook 03, sin garantizar compatibilidad con el checkpoint histórico |
| `scripts/01_generar_fbp_13_niveles.py` | FBP con 13 vistas de 10 a 180 | Simulación `scikit-image` |
| `scripts/02_reconstruccion_cs_tv_reimplementada.py` | ASTRA + L-BFGS-B + TV isotrópica suavizada | Reimplementación, **no** reemplazo comprobado del motor CS original |
| `scripts/03_entrenar_unet_reimplementada.py` | Entrenamiento desde NPZ pareados de train/val por paciente | Entrenamiento nuevo, **no** reproducción garantizada de pesos históricos |
| `scripts/04_inferencia_unet.py` | Carga estricta de checkpoint e inferencia | Requiere checkpoint compatible suministrado por quien ejecuta |
| `scripts/05_ampliacion_angular_fbp.py` | FBP 240, 360, 540, 720, 900, 1200 y DL opcional | **Nueva simulación**, no el código exacto de la ampliación original |
| `scripts/06_evaluar_npz_originales.py` | PSNR, SSIM, MAE por corte/paciente/nivel | Solo usa reconstrucciones disponibles en archivos NPZ |
| `scripts/07_evaluar_nodulos_roi.py` | Evaluación local en ROIs documentadas | No presupone que una ROI sea un nódulo sin anotación |
| `scripts/08_exportar_figuras.py` | Gráficos de métricas y montaje 13 niveles | Requiere resultados existentes |
| `scripts/09_verificar_entorno.py` | Comprobación de dependencias | Diagnóstico |
| `scripts/10_crear_manifest_npz.py` | Partición nueva train/val/test agrupada por paciente | No reproduce los splits originales del proyecto |
| `tests/test_experimentos_tc.py` | Pruebas sintéticas | No prueba resultados clínicos |

## Preparación

Ejecutar Python 3.11 en VS Code. Dependencias básicas:

```powershell
python -m pip install -r requirements_experimentos.txt
python scripts/09_verificar_entorno.py
python -m unittest discover -s tests -p "test_experimentos_tc.py"
```

ASTRA Toolbox es adicional; su instalación depende de plataforma. Solo se necesita para el script 02. El comando anterior **no** instala ASTRA.

## Ejemplos mínimos

Generar las 13 FBP a partir de **un DICOM de una TC real**:

```powershell
python scripts/01_generar_fbp_13_niveles.py --dicom "RUTA_A_UN_DICOM.dcm" --salida "salidas_notebooks/fbp_prueba" --normalizacion atenuacion_4_071
```

Ejecutar la reimplementación CS sobre una FBP y referencia obtenidas con el script anterior:

```powershell
python scripts/02_reconstruccion_cs_tv_reimplementada.py --entrada "salidas_notebooks/fbp_prueba/fbp_n0030.npz" --salida "salidas_notebooks/cs_n0030.npz"
```

Evaluar reconstrucciones NPZ históricas (elegir **la escala correcta**):

```powershell
python scripts/06_evaluar_npz_originales.py --resultados "RUTA_A_RESULTADOS/deep_learning/reconstrucciones_validacion" --salida "salidas_notebooks/evaluacion" --data-range 4.071 --solo-niveles-originales
```

Ampliar vistas desde un NPZ de referencia:

```powershell
python scripts/05_ampliacion_angular_fbp.py --referencia-npz "salidas_notebooks/fbp_prueba/fbp_n0180.npz" --salida "salidas_notebooks/ampliacion"
```

Gráficas desde CSV:

```powershell
python scripts/08_exportar_figuras.py --metricas-csv "salidas_notebooks/evaluacion/metricas_por_corte.csv" --salida "salidas_notebooks/figuras"
```

Inferencia solamente con pesos compatibles:

```powershell
python scripts/04_inferencia_unet.py --entrada "salidas_notebooks/fbp_prueba/fbp_n0030.npz" --checkpoint "RUTA_A_CHECKPOINT/unet_mejor.pt" --salida "salidas_notebooks/dl_n0030.npz"
```

Crear un manifiesto nuevo por paciente, si aún no existe uno histórico:

```powershell
python scripts/10_crear_manifest_npz.py --resultados "RUTA_A_PARES_NPZ" --salida "salidas_notebooks/manifest_unet_nuevo.csv"
```

Entrenamiento nuevo con manifest preparado de parejas NPZ (plantilla en `config/ejemplo_manifest_unet.csv`):

```powershell
python scripts/03_entrenar_unet_reimplementada.py --manifest "RUTA_A_MANIFEST_COMPLETO.csv" --salida "salidas_notebooks/entrenamiento_unet" --epocas 10
```

Evaluación de ROI solamente después de completar las coordenadas y la fuente de anotación:

```powershell
python scripts/07_evaluar_nodulos_roi.py --resultados "RUTA_A_RESULTADOS/deep_learning/reconstrucciones_validacion" --roi-csv "RUTA_A_ROI_VERIFICADAS.csv" --salida "salidas_notebooks/roi" --data-range 4.071
```

## Normalización y comparabilidad

El proyecto trabajó con más de una representación:

- `atenuacion_4_071`: `clip(HU, -1000, 3071)` y luego `(HU + 1000) / 1000`. Rango 0 a 4.071.
- `escala_0_1`: `clip((HU + 1000) / 2000, 0, 1)`. Rango 0 a 1. Este procesamiento figura en códigos originales del análisis de nódulos.

Los valores PSNR, SSIM y MAE **no deben combinarse** entre escalas sin una transformación validada. Para NPZ sin `data_range`, los evaluadores exigen `--data-range` explícito. No inferirlo a partir de máximos de imagen.

La generación de 240–1200 vistas siempre usa ángulos equiespaciados en `[0°, 180°)` y **no** mide reducción de dosis real. La inferencia de U-Net con `n > 180` utiliza un canal `n / 180 > 1`: es una extrapolación, no una validación automáticamente sustentada.

Para sostener equivalencia con los resultados originales todavía se necesitan los **scripts históricos íntegros**, la geometría/proyector ASTRA original, la normalización y el checkpoint exacto `unet_mejor.pt`. Un `state_dict` que cargue correctamente no demuestra por sí solo idéntico preprocesamiento.

## Seguridad de datos y versiones

No publicar carpetas DICOM LIDC-IDRI, NPZ de resultados masivos, `.pt` de pesos, identificadores vinculables a pacientes clínicos ni rutas locales con datos de usuario. Los archivos `.py` no escriben sobre entradas; las salidas se generan en las rutas indicadas.

Este paquete se creó para **consolidar código publicable** y se probó parcialmente con datos sintéticos. No constituye una reproducción verificada de los análisis clínicos originales.
