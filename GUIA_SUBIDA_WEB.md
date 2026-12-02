# Subir el proyecto desde GitHub web

1. Abre el repositorio vacío y pulsa **uploading an existing file** en **Quick setup**.
2. En Windows, extrae el ZIP y abre la carpeta `reconstruccion_tc_para_subir_github`.
3. Selecciona **todo el contenido de la carpeta**, no el ZIP ni la carpeta exterior, y arrástralo al cuadro de subida de GitHub.
4. Confirma que veas `README.md`, `requirements.txt`, `.gitignore` y las carpetas `src`, `scripts`, `config`, `tests`, `legacy` y `data`.
5. Abajo, escribe `Agregar codigo fuente y documentacion inicial` y pulsa **Commit changes**.
6. Al volver a **Code**, deberías ver el `README.md` renderizado.

Todos los códigos de ejecución son `.py`: scripts Python independientes. Las instrucciones van en los archivos Markdown `.md`, no en comentarios dentro del código. No hay notebooks `.ipynb` en este paquete. Para reproducir exactamente los resultados del PPT, todavía es necesario localizar el notebook original y el checkpoint histórico, tal como se indica en `README.md` y `legacy/README.md`.

**Atención:** si deseas compartir el repositorio solo con docentes, cambia la visibilidad `Public` a `Private` desde **Settings → General → Danger Zone → Change repository visibility**; después invítalos desde **Settings → Collaborators**. No subas DICOM, datos completos, pesos ni `.venv`.
