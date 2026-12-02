# Subir este proyecto a GitHub desde Windows

## Opción A: GitHub Desktop (más simple)

1. Descarga [GitHub Desktop](https://desktop.github.com/) e inicia sesión con tu cuenta de GitHub.
2. **Descomprime** `reconstruccion_tc_submuestreo_github.zip` en una carpeta definitiva, por ejemplo en el Escritorio. No agregues el ZIP como un solo archivo: GitHub debe mostrar el README y las carpetas del código.
3. Abre GitHub Desktop → **File → Add local repository...** y selecciona la carpeta descomprimida. Si aparece la opción de crear un repositorio en ella, confírmala.
4. En *Summary*, escribe `Código inicial del proyecto TC` y pulsa **Commit to main**.
5. Pulsa **Publish repository**, usa el nombre `reconstruccion-tc-submuestreo-angular` y marca **Keep this code private** hasta que compartas el trabajo con docentes.
6. Pulsa **Publish Repository** y comprueba que en github.com se vean `README.md`, `src/`, `config/`, `scripts/`, `legacy/` y `tests/`.
7. En GitHub abre **Settings → Collaborators / Collaborators and teams → Add people** para invitar a los docentes, según la interfaz de tu cuenta. También puedes compartir la URL si decides crear el repositorio público.

Documentación oficial: [publicar un repositorio con GitHub Desktop](https://docs.github.com/en/desktop/adding-and-cloning-repositories/adding-an-existing-project-to-github-using-github-desktop?platform=windows).

## Opción B: VS Code + PowerShell + Git

1. Crea un repositorio **vacío** en [github.com/new](https://github.com/new). No marques README, .gitignore ni License: ya están preparados los archivos necesarios.
2. Abre la carpeta descomprimida en VS Code y abre Terminal → New Terminal.
3. Ejecuta los comandos en esa carpeta:

```powershell
git --version
git init
git branch -M main
git add .
git status --short
git commit -m "Codigo inicial: TC FBP CS-TV U-Net"
git remote add origin https://github.com/TU_USUARIO/reconstruccion-tc-submuestreo-angular.git
git push -u origin main
```

Reemplaza `TU_USUARIO` por tu nombre de usuario de GitHub. Cuando GitHub solicite autenticación, sigue el inicio de sesión mediante navegador o gestor de credenciales; no escribas una contraseña tradicional en la terminal.

Para futuras actualizaciones:

```powershell
git add .
git commit -m "Actualiza codigo y documentacion"
git push
```

## Antes de publicar

- Confirma que **NO** haya archivos `.dcm`, `.npz`, `.pt`, `.pth`, `.zip`, IDs de pacientes en tablas de resultados o capturas de archivos con rutas personales.
- Verifica que el contenido de `legacy/` no incluya nombres de usuario/rutas privadas. En este paquete se sustituyeron las rutas personales conocidas por rutas relativas, pero siempre conviene revisar antes de subir.
- No publiques un notebook original si incluye datos embebidos, salidas con rutas locales, tokens o información sensible. Primero límpialo y revisa sus celdas.
- Si el repositorio es privado, **debes invitar explícitamente a los docentes** para que puedan acceder.

Documentación GitHub: [agregar código local a un repositorio](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github?platform=windows).
