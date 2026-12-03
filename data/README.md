# Obtención de datos sin incorporarlos al repositorio

Fuente: [The Cancer Imaging Archive — LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/).

1. Descargar el manifiesto oficial de la colección desde TCIA.
2. Utilizar **NBIA Data Retriever** para obtener los DICOM que se necesiten localmente.
3. Conservar la organización por paciente, serie y corte; verificar `PatientID`, `SeriesInstanceUID` y `SOPInstanceUID` antes de analizar resultados.
4. Para el estudio de nódulos, obtener también las anotaciones disponibles en TCIA y revisar la correspondencia con cada DICOM.
5. No copiar DICOM, manifiestos con rutas locales, anotaciones identificables ni checkpoints a GitHub.

La colección completa incluye 1.010 pacientes (fuente TCIA); el inventario local del proyecto y la muestra utilizada en cada experimento son subconjuntos distintos.

Los datos se deben guardar fuera de la raíz del repositorio o dentro de `data/` (ignorados por Git). No se incluyen aquí para preservar tamaño y trazabilidad.
