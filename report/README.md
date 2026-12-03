# Informe IEEE - reconstrucción TC

Este directorio incluye el informe IEEE de doble columna, las fuentes LaTeX, la bibliografía y las imágenes originales usadas en la evaluación.

## Archivos
- `main.tex`: documento LaTeX (IEEEtran).
- `referencias.bib`: referencias bibliográficas.
- `figuras/`: figuras de preprocesamiento y resultados.
- `Informe_IEEE_TC_Columnas_Equilibradas.pdf`: PDF final compilado (7 páginas).

## Compilación
Con una instalación de LaTeX que incluya `IEEEtran`, `biblatex` y `biber`:

```bash
latexmk -pdf main.tex
```

Para compilar de forma manual: ejecutar `pdflatex main`, `biber main` y `pdflatex main` dos veces.

## Alcance
El informe usa PSNR y SSIM como métricas finales y distingue los resultados promedio de validación de la evaluación controlada. La ampliación angular se describe como análisis exploratorio. El proyecto simula proyecciones a partir de imágenes DICOM previamente reconstruidas; no mide reducción de dosis.
