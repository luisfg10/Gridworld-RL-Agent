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
    )

    # Agent
    AGENT_EPSILON: float = float(os.getenv("AGENT_EPSILON", "").strip() or 0.1)
    AGENT_GAMMA: float = float(os.getenv("AGENT_GAMMA", "").strip() or 0.9)
    AGENT_ALPHA: float = float(os.getenv("AGENT_ALPHA", "").strip() or 0.2)
    AGENT_USE_EPSILON_DECAY: bool = os.getenv(
        "AGENT_USE_EPSILON_DECAY", "FALSE").upper() == "TRUE"
    AGENT_EPSILON_DECAY_N: int = int(
        os.getenv("AGENT_EPSILON_DECAY_N", "").strip() or 100
    )
    AGENT_EPSILON_DECAY_FACTOR: float = float(
        os.getenv("AGENT_EPSILON_DECAY_FACTOR", "").strip() or 0.1
    )
    AGENT_STATE_ACTION_UNSEEN_VALUE: int = int(
        os.getenv("AGENT_STATE_ACTION_UNSEEN_VALUE", "").strip() or 5
    )

    # Run
    N_EPISODES: int = int(os.getenv("N_EPISODES", "").strip() or 10)
    LOAD_SAVED_RUN: str | bool = (
        False if os.getenv("LOAD_SAVED_RUN", "FALSE") == "FALSE"
        else os.getenv("LOAD_SAVED_RUN")
    )