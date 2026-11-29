"""
Funciones para guardar los resultados de las corridas
del agente.
"""

import json
from pathlib import Path


def export_json(
        results: dict | list,
        path: str
) -> None:
    """
    Recibe un diccionario y una ruta dentro del proyecto actual,
    y se encarga de escribir dicho diccionario a un archivo JSON.

    Si no existe el directorio, se crea.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=4)


def load_json(path: str) -> dict | list:
    """
    Recibe la ruta de un archivo JSON y devuelve un objeto de Python
    con dicho objeto.

    Raises
    ------
    FileNotFoundError
        Si no existe la ruta especificada.
    json.JSONDecodeError
		Si el archivo no es un JSON válido.
    """
    with Path(path).open(encoding="utf-8") as input_file:
        return json.load(input_file)