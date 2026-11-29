import random

from config import AppConfig
from src.agents.schemas import (
    BasicAgentQTableCache,
    BasicAgentQTableInternal,
)
from src.environment.gridworld import Gridworld
from src.utils.cache_utils import export_json, load_json

class BasicAgent:
    """
    Clase para la versión inicial del agente: usa Q-learning
    para su aprendizaje en el entorno de Gridworld, y para su
    estado sólamente tiene información sobre su posición en el
    tablero (x, y) y su orientación 'o' (N, E, S, W).
    """

    def __init__(
            self,
            *,
            epsilon: float = 0.1,
            gamma: float = 0.9,
            alpha: float = 0.2,
            use_epsilon_decay: bool = True,
            epsilon_decay_n: int = 100,
            epsilon_decay_factor: float = 0.1,
            training_cache_dir: str = AppConfig.AGENT_TRAINING_CACHE
    ) -> None:
        """
        Inicia la instancia de la clase BasicAgent.

        Parameters
        ----------
        epsilon: float
            La tasa con la que el agente debe escoge la exploración
            aleatoria al moverse en el tablero.
            El (1 - epsilon) restante de las veces escoge la acción con mayor
            recompensa según su entrenamiento.
        gamma: float
            El factor de descuento asociado a las recompensas
            futuras derivadas de estar en el estado s_t+1 y seguir
            la política óptima.
        alpha: float
            La tasa de aprendizaje: este parámetro controla la importancia
            que se le da al aprendizaje de los episodios más recientes vs.
            los episodios más antiguos.
            Este parámetro es útil para situaciones con ambientes dinámicos
            en el tiempo. Sin embargo, en el ambiente actual de Gridworld puede
            no tener mayor relevancia ya que es estático y los obstáculos se
            mueven de forma aleatoria.
        use_epsilon_decay: bool
            Si se usa o no la técnica de épsilon decay. Con esta técnica, se
            reduce progresivamente la tasa de exploración aleatoria del agente conforme
            consigue más iteraciones, con la expectativa de que dado un número suficiente
            de episodios logre encontrar la política óptima y no requiera de mayor
            exploración.
        epsilon_decay_n: int
            Si use_epsilon_decay=True, el número de episodios para evaluar la reducción de
            epsilon.
        epsilon_decay_factor: float
            Si use_epsilon_decay=True, el factor por el cual se multiplica epsilon para
            reducirlo. Debe estar entre 0 y 1, no incluyente.
        training_cache_dir: str
            Ubicación dentro del proyecto para guardar / cargar resultados de
            entrenamientos presentes / futuros.
            Asume que el directorio escogido tiene dos subcarpetas:
            - qtables/: Para guardar los resultados de cada corrida.
            - results/: Para guardar el rendimiento de cada corrida.

        Attributes
        ----------
        ...
        self.q_table: dict[tuple[tuple[int, int, str], str], int]
            Diccionario donde se almacenará el aprendizaje iterativo del agente.
            La llave del diccionario es una tupla de tipo (estado, acction), donde el estado
            a su vez es una tupla de forma (x, y, o), donde x es la posición horizontal en el
            tablero, y la posición vertical, y o es la orientación (N, E, S, W).
            La llave del diccionario es la recompensa asociada a ejecutar la acción a en el estado
            s.
            Se inicializa inicialmente vacío, para ser poblado de forma progresiva según aprende el
            agente.
        """
        # Check de validez de parámetros
        for var in [epsilon, gamma, alpha]:
            if (
                not isinstance(var, float)
                or var < 0
                or var > 1
            ):
                raise ValueError(
                    "Invalid value of one of 'epsilon', 'gamma', 'alpha'. "
                    f"Expected a float between 0 and 1, got {var} instead."
                )
        if not isinstance(use_epsilon_decay, bool):
            use_epsilon_decay = True
        if use_epsilon_decay is True:
            if (
                not isinstance(epsilon_decay_n, int)
                or epsilon_decay_n < 0
            ):
                raise ValueError(
                    "Invalid value for 'epsilon_decay_n'. "
                    "Expected a positive integer."
                )
            if (
                not isinstance(epsilon_decay_factor, float)
                or epsilon_decay_factor < 0
                or epsilon_decay_factor > 1
            ):
                raise ValueError(
                    "Invalid value for 'epsilon_decay_factor'. "
                    "Expected a float between 0 and 1."
                )

        # Guardar parámetros como atributos
        self.epsilon = epsilon
        self.gamma = gamma
        self.alpha = alpha
        self.use_epsilon_decay = use_epsilon_decay
        self.epsilon_decay_n = (
            epsilon_decay_n
            if use_epsilon_decay is True
            else None
        )
        self.epsilon_decay_factor = (
            self.epsilon_decay_factor
            if use_epsilon_decay is True
            else None
        )
        self.training_cache_dir = training_cache_dir

        # Guardar la q-table, inicialmente de forma vacía
        self.qtable: dict[tuple[tuple[int, int, str], str], int] = {}


    def get_state_action_value(
            self,
            state: tuple[int, int, str],
            action: str,
            *,
            default_value: int = 10
    ) -> int:
        """
        Obtiene el valor de self.qtable asociado con tomar la acción a en
        el estado s. Si no se encuentra, retorna default_value.

        Un valor alto de default_value puede a su vez fomentar la exploración
        del agente en los primeros episodios. 
        """
        if action is None:  # Si ya no hay acciones disponibles
            return 0
        return self.qtable.get((state, action), default_value)

    def select_action(
            self,
            state: tuple[int, int, str],
            *,
            posible_actions: list[str] | None,
            method: str = "epsilon"
    ) -> str | None:
        """
        Escoge la acción a tomar por el agente dado un estado (x, y, o) y un
        método de selección, que puede ser "epsilon" (incluye exploración aleatoria)
        o "best" (escoge la mejor acción de todas las posibles).        
        """
        if posible_actions is None:
            return None
        if method not in ["epsilon", "best"]:
            raise ValueError(
                f"Invalid value for 'method': {method}. "
                "Expected 'epsilon' or 'best'."
            )
        # Aplicar epsilon-greedy
        if method == "epsilon" and random.random() > self.epsilon:
            return random.choice(posible_actions)
        # Escoger la mejor acción
        best_action = None
        best_value = None
        for action in posible_actions:
            value = self.get_state_action_value(state, action)
            if best_value is None or value > best_value:
                best_value = value
                best_action = action
        return best_action

    def update_values(
            self,
            state:tuple[int, int, str],
            action:str,
            next_state:tuple[int, int, str],
            next_state_possible_actions: list[str] | None,
            reward:int
    ) -> None:
        """
        Usa la ecuación del Q-learning para actualizar el valor
        asociado a una pareja estado-acción dentro del atributo self.qtable.

        Parameters
        ----------
        state: tuple[int, int, str]
            Tupla (x, y, o) con el estado actual del agente.
        action: str
            La acción a tomar por el agente.
        next_state: tuple[int, int, str]
            Tupla (x, y, o) con el estado s_t+1 dle agente, resultado de tomar
            la acción a en el estado s.
        reward: int
            La recompensa, provista por el ambiente, resultado de ejecutar la
            acción a en el estado s.

        Returns
        -------
        None
            Actualiza el valor de self.qtable.
        """
        best_next_action = self.select_action(
            next_state,
            posible_actions=next_state_possible_actions,
            method="best"
        )

        old_learning = (1 - self.alpha) * self.get_state_action_value(state, action)
        new_learning = self.alpha * (
            reward + (
                self.gamma * self.get_state_action_value(next_state, best_next_action)
            )
        )

        self.qtable[(state, action)] = old_learning + new_learning

    @staticmethod
    def _normalize_qtable(
            qtable: dict | list,
            direction: str
    ) -> dict | list:
        """
        Convierte el qtable entre el formato interno y uno compatible con JSON.

        Parameters
        ----------
        qtable: dict | list
            El qtable interno al exportar, o una lista de entradas JSON al importar.
        action: Literal["import", "export"]
            "import" convierte registros JSON en un diccionario.
            "export" convierte el diccionario interno en registros JSON.
        """
        if direction == "export":
            # Validar antes de exportar que el objeto tenga formato válido
            internal_qtable = BasicAgentQTableInternal.model_validate(qtable).root
            exported_qtable = [
                {"state": state, "action": action, "value": value}
                for (state, action), value in internal_qtable.items()
            ]
            return exported_qtable

        if direction == "import":
            # Validar antes de importar que el objeto tenga formato válido
            entries = BasicAgentQTableCache.model_validate(qtable).root
            imported_qtable = {}
            for entry in entries:
                key = (entry["state"], entry["action"])
                if key in imported_qtable:
                    raise ValueError(
                        f"Duplicate qtable entry for state/action: {key}."
                    )
                imported_qtable[key] = entry.value
            return imported_qtable

        raise ValueError(
            f"Value for direction not recognized: {direction}."
        )

    def run(
            self,
            *,
            env: Gridworld,
            episodes:int = 1000,
            save_run: bool = True,
            load_saved_run: bool | str = False
    ) -> dict[tuple[tuple[int, int, str], str], int]:
        """
        Ejecuta el algoritmo de Q-learning en un ambiente dado y por
        una cantidad dada de episodios, que se ejecutan hasta que se
        llegue a un estado terminal, es decir, donde no hayan más
        acciones posibles.

        Parameters
        ----------
        env: Gridworld
            Una instancia inicializada del ambiente donde actuará el
            agente.
        episodes: int
            El número de episodios a ejecutar.
        save_run: bool
            Si se escoge como True, los resultados del entrenamiento
            se guardarán en un archivo JSON dentro del directorio escogido
            en la inicialización de la clase.
        load_saved_run: bool | str
            En caso de ser False, el atributo de la qtable comienza desde ceros.
            También se puede proveer una ruta con el nombre de un archivo a cargar.

        Returns
        -------
        dict[tuple[tuple[int, int, str], str], int]
            self.qtable
        """
        # Cargar resultados previos
        if isinstance(load_saved_run, str) and len(load_saved_run) > 0:
            cache = self._normalize_export_qtable(
                qtable=load_json(load_saved_run),
                direction="import"
            )
            self.qtable = cache

        # Ejecutar entrenamiento
        for episode in range(episodes):
            env.reset_env()
            state = self.env.get_agent_state()

            possible_actions = env.get_possible_agent_actions()
            action = self.select_action(
                state,
                posible_actions=possible_actions
            )
            # Ejecución del agente hasta llegar a un nodo terminal
            while possible_actions is not None:
                # Obtener reward, next state, next action
                next_state, reward = env.register_agent_action(action)
                possible_actions = env.get_possible_agent_actions()
                next_action = self.select_action(next_state)

                # Actualizar qtable
                self.update_values(
                    state=state,
                    action=action,
                    next_state=next_state,
                    reward=reward
                )

                # Actualizar para el siguiente ciclo
                state, action = next_state, next_action

            # Aplicar epsilon decay cada n episodios
            if (
                self.use_epsilon_decay
                and (episode + 1) % self.self.epsilon_decay_n == 0
            ):
                self.epsilon *= self.epsilon_decay_factor

        # Guardar los resultados de la ejecución

        return self.qtable
