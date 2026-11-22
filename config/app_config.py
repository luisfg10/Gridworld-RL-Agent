import os

from dotenv import load_dotenv
from loguru import logger


class AppConfig:
    """
    Clase para guardar las configuraciones del proyecto,
    provistas como variables de entorno.    
    """
    # Directorios predeterminados
    DOTENV_FILE_PATH: str = "config/.env"
    AGENT_TRAINING_CACHE: str = "training_cache/"

    # Cargar archivo .env de directorio predetermiando
    load_dotenv(
        os.path.join(os.getcwd(), f"{DOTENV_FILE_PATH}"),
        override=True
    )  # Luego de esta línea se pueden definir las variables con os.getenv()