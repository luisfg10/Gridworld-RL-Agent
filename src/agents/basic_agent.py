import random
from pathlib import Path

from loguru import logger

from config import AppConfig
from src.agents.schemas import (
    BasicAgentQTableCache,
    BasicAgentQTableInternal,
)
from src.environment.gridworld import Gridworld
from src.utils.cache_utils import export_json, load_json
from src.utils.plotting_utils import save_training_plots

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
            state_action_unseen_value: int = 10,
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
        state_action_unseen_value: int
            El valor inicial de una pareja (estado, acción) aún no vista por el agente
            (no presente en qtable). Valores altos de esta variable pueden fomentar la
            exploración temprana del agente.
        training_cache_dir: str
            Ubicación dentro del proyecto para guardar / cargar resultados de
            entrenamientos presentes / futuros.
            Asume que el directorio escogido se divide en subcarpetas basadas en cada
            corrida. e.g., run_01/, run_02/, etc.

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
                    "Expected a non-negative integer."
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
        self.state_action_unseen_value = state_action_unseen_value
        self.epsilon_decay_n = (
            epsilon_decay_n
            if use_epsilon_decay is True
            else None
        )
        self.epsilon_decay_factor = (
            epsilon_decay_factor
            if use_epsilon_decay is True
            else None
        )
        self.training_cache_dir = training_cache_dir

        # Guardar la q-table, inicialmente de forma vacía
        self.qtable: dict[tuple[tuple[int, int, str], str], int] = {}

        logger.debug("BasicAgent class initialized.")


    def get_state_action_value(
            self,
            state: tuple[int, int, str],
            action: str
    ) -> int:
        """
        Obtiene el valor de self.qtable asociado con tomar la acción a en
        el estado s. Si no se encuentra, retorna default_value.

        Un valor alto de default_value puede a su vez fomentar la exploración
        del agente en los primeros episodios. 
        """
        if action is None:  # Si ya no hay acciones disponibles
            return 0
        return self.qtable.get((state, action), self.state_action_unseen_value)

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
                key = (entry.state, entry.action)
                if key in imported_qtable:
                    raise ValueError(
                        f"Duplicate qtable entry for state/action: {key}."
                    )
                imported_qtable[key] = entry.value
            return imported_qtable

        raise ValueError(
            f"Value for direction not recognized: {direction}."
        )

    def _solve_run_exports(
            self,
            episodes: int,
            episode_rewards: list[int],
            episode_steps: list[int],
            goal_achievements: list[bool],
            states_heatmap: dict[tuple[int, int, str], int],
            env_board_size: tuple[int, int],
            env_start_pos: tuple[int, int],
            env_end_pos: tuple[int, int],
            env_n_obstacles: int ,
            env_obstacle_movement: str
    ) -> None:
        """
        Genera los archivos de resultados para una corrida del agente.

        Parameters
        ----------
        env_*
            Atributos del ambiente.
        episodes: int
            El número de episodios por el cual corrió el agente.
        episode_rewards: list[int]
            Lista con las recompensas totales de cada episodio, sin aplicar
            descuentos.
        goal_achievements: list[bool]
            Si se logró o no la meta última del agente, por episodio.

        Notes
        -----
        Crea una carpeta llamada run_x/ dentro del directorio para guardar
        los resultados de las ejecuciones, donde x es un número entero positivo.
        Crea qtable.json, results.json y gráficos en plots/.
        results.json contiene los hiperparámetros usados para el agente, así
        como las condiciones de ejecución, incluidos los episodios, y los reusltados
        de la ejecución, contando las recompensas del agente por episodio y si
        consiguió o no la meta última, por episodio.
        """
        # Verificar si existe el directorio con los resultados
        # Si no existe, crear
        cache_dir = Path(self.training_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Crear un nuevo directorio para la corrida actual siguiendo el formato
        # run_x. No sobreescribe directorios ya existentes
        run_number = 1
        while True:
            run_dir = cache_dir / f"run_{run_number:02d}"
            try:
                run_dir.mkdir()
                break
            except FileExistsError:
                run_number += 1

        exported_qtable = self._normalize_qtable(
            self.qtable,
            direction="export"
        )
        export_json(exported_qtable, str(run_dir / "qtable.json"))

        results = {
            "agent": {
                "epsilon": self.epsilon,
                "gamma": self.gamma,
                "alpha": self.alpha,
                "use_epsilon_decay": self.use_epsilon_decay,
                "epsilon_decay_n": self.epsilon_decay_n,
                "epsilon_decay_factor": self.epsilon_decay_factor,
            },
            "environment": {
                "board_size": env_board_size,
                "start_pos": env_start_pos,
                "end_pos": env_end_pos,
                "n_obstacles": env_n_obstacles,
                "obstacle_movement": env_obstacle_movement,
            },
            "run": {
                "episodes": episodes,
                "episode_rewards": episode_rewards,
                "episode_steps": episode_steps,
                "goal_achievements": goal_achievements
            }
        }
        export_json(results, str(run_dir / "results.json"))
        save_training_plots(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            goal_achievements=goal_achievements,
            states_heatmap=states_heatmap,
            board_size=env_board_size,
            output_dir=run_dir / "plots"
        )

        logger.success(
            f"Agent run saved successfully to {run_dir}."
        )

    def run(
            self,
            *,
            env: Gridworld,
            episodes:int = 1000,
            save_run: bool = True,
            load_saved_run: bool | str = False
    ) -> None:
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
            También se puede proveer el nombre de una corrida pasada (e.g., run_01),
            para que el entrenamiento comience desde los valores guardados en dicha
            iteración.

        Returns
        -------
        dict[tuple[tuple[int, int, str], str], int]
            self.qtable
        """
        logger.debug(f"Running agent training for {episodes} episodes...")
        # Cargar resultados previos
        if isinstance(load_saved_run, str) and len(load_saved_run) > 0:
            logger.debug(f"Loading saved run : {load_saved_run}...")
            path = f"{self.training_cache_dir}{load_saved_run}/qtable.json"
            cache = self._normalize_qtable(
                qtable=load_json(path),
                direction="import"
            )
            self.qtable = cache

        # Ejecutar entrenamiento
        total_rewards = []
        total_steps = []
        goal_achievements = []
        states_heatmap = {}
        for episode in range(episodes):
            env.reset_env()
            state = env.get_agent_state()
            states_heatmap[state] = states_heatmap.get(state, 0) + 1

            possible_actions = env.get_possible_agent_actions()
            action = self.select_action(
                state,
                posible_actions=possible_actions
            )
            # Ejecución del agente hasta llegar a un nodo terminal
            episode_rewards = 0
            episode_steps = 0
            while True:
                # Obtener reward, next state, next action
                next_state, reward = env.register_agent_action(action)
                possible_actions = env.get_possible_agent_actions()
                next_action = self.select_action(
                    next_state,
                    posible_actions=possible_actions
                )

                # Actualizaciones para el siguiente ciclo
                self.update_values(
                    state=state,
                    action=action,
                    next_state=next_state,
                    next_state_possible_actions=possible_actions,
                    reward=reward
                )
                states_heatmap[next_state] = states_heatmap.get(next_state, 0) + 1
                state, action = next_state, next_action
                episode_rewards += reward
                episode_steps += 1

                # Si se llegó a un nodo terminal
                if possible_actions is None:
                    break

            total_rewards.append(episode_rewards)
            goal_achievements.append(env.goal_achieved())
            total_steps.append(episode_steps)

            # Aplicar epsilon decay cada n episodios
            if (
                self.use_epsilon_decay
                and (episode + 1) % self.epsilon_decay_n == 0
            ):
                self.epsilon *= (1 - self.epsilon_decay_factor)

        if save_run:
            self._solve_run_exports(
                episodes=episodes,
                episode_rewards=total_rewards,
                goal_achievements=goal_achievements,
                episode_steps=total_steps,
                states_heatmap=states_heatmap,
                env_board_size=env.board_size,
                env_start_pos=env.start_pos,
                env_end_pos=env.end_pos,
                env_n_obstacles=env.n_obstacles,
                env_obstacle_movement=env.obstacle_movement
            )
