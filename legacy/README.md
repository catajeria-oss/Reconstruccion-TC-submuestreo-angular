# Scripts históricos del proyecto y trazabilidad de resultados

El código de `legacy/` es una copia de los scripts utilizados para elaborar la evaluación original y el estudio ampliado. Se conservaron sus decisiones y nombres de funciones, y se reemplazaron referencias literales a rutas personales cuando estaban presentes.

- `estudio_tc_nodulos_final_reanudable.py`: pipeline original de 18 niveles, ROI, CSV, montajes y reanudación de experimentos; para **CS-TV original** busca las definiciones `calcular_tv`, `estimar_norma`, `calcular_fbp` y `calcular_cs` dentro del notebook `procesamiento_lidc_idri.ipynb`.
- `adaptador_unet_original.py`: recupera la clase `UNetReconstruccion` o equivalente desde el notebook, carga los pesos de `resultados_proyecto/deep_learning/unet_mejor.pt` y genera las inferencias en escala histórica. **No se debe inferir que esos pesos sean reproducibles en todos los casos; los controles históricos fueron 17/20**.
- `completar_unet_9_pacientes_18_niveles.py`: completa nuevas predicciones U-Net sin modificar las matrices históricas de FBP/CS-TV, evaluando las salidas.
- `diagnostico_unet_tres_pacientes.py`: ayuda a estudiar discrepancias de inferencia.
- `evaluacion_TC_integral_controlada.py`: métricas, reconstrucciones y análisis controlado de los 13 niveles históricos.
- `experimento_fotones_fijos.py`: análisis exploratorio separado para estudiar adquisición bajo supuestos controlados.

**Para reproducción exacta de las cifras del PPT falta proporcionar y revisar el notebook original** (`procesamiento_lidc_idri.ipynb`, sin datos/salidas personales) y disponer localmente del checkpoint entrenado. Este ZIP no contiene ese notebook ni los pesos porque no estaban en los archivos de código recuperados y no se deben inventar ni publicar los pesos clínicos.

**No mezclar** los resultados del motor histórico con el código independiente `src/cs_tv.py` o la U-Net nueva `src/unet.py` como si fueran numéricamente idénticos. Las diferencias de escalamiento histórico `×0,5` deben conservarse como hipótesis hasta verificar el origen.

Los scripts históricos pueden contener convenciones de carpetas locales que requieren ajustarse mediante sus argumentos CLI. Sus configuraciones predeterminadas se modificaron para no publicar rutas personales.
