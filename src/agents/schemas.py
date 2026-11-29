from pydantic import BaseModel, ConfigDict, RootModel


class BasicAgentQTableEntry(BaseModel):
    """
    Esquema para el formato en el que se guarda la Qtable
    al exportar a JSON.    
    """
    model_config = ConfigDict(extra="forbid")

    state: tuple[int, int, str]
    action: str
    value: int | float


class BasicAgentQTableCache(RootModel[list[BasicAgentQTableEntry]]):
    ...


class BasicAgentQTableInternal(
    RootModel[dict[tuple[tuple[int, int, str], str], int | float]]
):
    ...