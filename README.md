**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Luego, en cualquier sistema:
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Registrar el entorno como kernel de Jupyter (con el entorno activado). Se hace **una sola vez por
equipo**; solo se repite si se vuelve a crear el `.venv` o se mueve la carpeta del proyecto:
```bash
python -m ipykernel install --user --name grupo3 --display-name "Python (.venv grupo3)"
```