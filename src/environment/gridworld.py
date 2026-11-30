import random

from loguru import logger


class Gridworld:
    """
    Definición del entorno de Gridworld.

    Considera un tablero rectangular nxm, con una
    casilla fija de salida, una casilla fija de llegada,
    y un número dado de obstáculos.
    """

    REWARDS: dict[str, int] = {
        "blank": -1,
        "obstacle": -100,
        "target": 100
    }
    ORIENTATIONS: list[str] = ["N", "E", "S", "W"]
    ORIENTATION_MOVEMENT_MAPPINGS: dict[str, tuple[int, int]] = {
        "N": (0, -1),
        "E": (1, 0),
        "S": (0, 1),
        "W": (-1, 0)
    }

    def __init__(
            self,
            board_size: tuple[int, int] = (8, 8),
            start_pos: tuple[int, int] = (0, 0),
            end_pos: tuple[int, int] = (7, 7),
            n_obstacles: int = 5,
            obstacle_movement: str = 'any'            
    ) -> None:
        """
        Inicia la instancia de la clase Gridworld.

        Parameters
        ----------
        board_size: tuple[int, int]
            El tamaño del tablero rectangular, en forma de tupla.
            Indica el número de fila sy columnas, respectivamente.
        start_pos: tuple[int, int] = (0, 0),
            La posición fija de salida del agente al inicio de cada
            episodio.
        end_pos: tuple[int, int] = (7, 7)
            La ubicación de la casilla de llegada, que es el objetivo
            que el agente debe aprender a alcanzar a lo largo de su
            entrenamiento.
        n_obstacles: int
            El número de obstáculos a incluir dentro de la tablero.
            Si el agente se desplaza hacia alguno de estos obstáculos,
            obtendrá una recompensa negativa y el episodio se dará por
            finalizado.
        obstacle_movement: str
            El tipo de movimiento de los obstáculos tras cada movimiento
            del agente. Opciones disponibles:
            - "any": Los obstáculos pueden moverse aleatoriamente a cualquier
            casilla en blanco de la tablero, siempre y cuando no esté
            ocupada por otro obstáculo ni por el agente.
            - "next": Igual que "any", solo que los obstáculos solo pueden
            moverse a casillas adyacentes a su posición actual (up, down,
            left, right).
            - "fixed": Los obstáculos no se mueven.
        """
        # ----------------------------------------------------------------------
        # Checks de consistencia de parámetros

        for param in [board_size, start_pos, end_pos]:
            if (
                not isinstance(param, tuple)
                or len(param) != 2
                or not all(isinstance(x, int) for x in param)
                or any(x < 0 for x in param)
            ):
                raise ValueError(
                    "Invalid value for one of the following parameters: "
                    "'board_size', 'start_pos', 'end_pos'. "
                    "Expected tuple of two positive integer elements. "
                )

        if any(
            param[0] > board_size[0]
            or param[1] > board_size[1]
            for param in [start_pos, end_pos]
        ):
            raise ValueError(
                "Invalid value for either 'start_pos' or 'end_pos'. "
                "At least one of the values falls outside the board's size."
            )

        if (
            not isinstance(n_obstacles, int)
            or n_obstacles < 0
            or n_obstacles >= (board_size[0] * board_size[1]) // 2
        ):
            raise ValueError(
                "Invalid value for 'n_obstacles': "
                "must be an int between 0 and "
                f"{(board_size[0] * board_size[1]) // 2}"
            )

        if obstacle_movement not in ["any", "next", "fixed"]:
            raise ValueError(
                "Invalid value provided for 'obstacle_movement'. "
                "Needs to be one of ['any', 'next', 'fixed']."
            )

        # ----------------------------------------------------------------------
        # Procesar parámetros y guardar a la clase

        self.board_size = board_size
        self.start_pos = start_pos
        self.agent_pos = start_pos
        self.agent_orientation = random.choice(self.__class__.ORIENTATIONS)
        self.end_pos = end_pos
        self.n_obstacles = n_obstacles
        self.obstacle_movement = obstacle_movement

        self._place_obstacles()

        logger.debug("Gridworld class intialized.")

    def _place_obstacles(self) -> None:
        """
        Ubica los obstáculos dentro de la tablero.
        Depende de los atributos:
            self.n_obstacles
            self.obstacle_movement

        Notes
        -----
        Los obstáculos se organizan de forma secuencial, ya que
        no pueden moverse hacia la casilla del agente, la casilla
        de llegada, una casilla ocupada por otro obstáculo, o salirse
        de la tablero.

        Si self.obstacle_movement == "next", se verifica
        que el agente tenga movimientos disponibles antes de moverlo.
        Si no hay movimientos disponibles, se queda en su lugar.
        """
        # Si ya existen los obstáculos
        if hasattr(self, "obstacles") and self.obstacles is not None:
            if self.obstacle_movement == "fixed":
                return
            elif self.obstacle_movement == "next":
                new_obstacles = self.obstacles.copy()
                for pos in range(0, self.n_obstacles):
                    movements = random.shuffle([
                        (-1, 0), (1, 0), (0, 1), (0, -1)
                    ])
                    other_obstacles = [
                        obs for obs in self.obstacles
                        if obs != self.obstacles[pos]
                    ]
                    for mov in movements:
                        test_pos = (
                            self.obstacles[pos][0] + mov[0],
                            self.obstacles[pos][1] + mov[1],
                        )
                        if (
                            test_pos != self.agent_pos
                            and test_pos != self.end_pos
                            and test_pos not in other_obstacles
                            and self.obstacles[0] >= 0
                            and self.obstacles[0] <= self.board[0] - 1
                            and self.obstacles[1] >= 0
                            and self.obstacles[1] <= self.board[1] - 1
                        ):
                            new_obstacles[pos] = test_pos

            elif self.obstacle_movement == "any":
                new_obstacles = self.obstacles.copy()
                for pos in range(0, self.n_obstacles):
                    other_obstacles = [
                        obs for obs in self.obstacles
                        if obs != self.obstacles[pos]
                    ]
                    while True:
                        test_pos = (
                            random.randint(0, self.board_size[0] - 1),
                            random.randint(0, self.board_size[1] - 1)
                        )
                        if (
                            test_pos != self.agent_pos
                            and test_pos != self.end_pos
                            and test_pos not in other_obstacles
                        ):
                            new_obstacles[pos] = test_pos
                            break
                self.obstacles = new_obstacles

        # Si aún no existen los obstáculos
        else:
            obstacles = []
            for i in range(0, self.n_obstacles):
                while True:
                    test_pos = (
                        random.randint(0, self.board_size[0] - 1),
                        random.randint(0, self.board_size[1] - 1)
                    )
                    if (
                        test_pos != self.agent_pos
                        and test_pos != self.end_pos
                        and test_pos not in obstacles
                    ):
                        obstacles.append(test_pos)
                        break
            self.obstacles = obstacles

    def get_possible_agent_actions(self) -> list[str] | None:
        """
        Devuelve las acciones posibles que puede tomar el agente
        según su posición inicial.
        
        A menos de que esté en la casilla de llegada o sobre un
        obstáculo, puede moverse hacia el frente o girar hacia
        la izquierda o hacia la derecha. Esto permite que el
        agente se desplace hacia las paredes de la tablero,
        así como hacia obstáculos.

        Si la función devuelve None, se entiende implícitamente
        que es un nodo terminal y no hay más acciones posibles.
        """
        if (
            self.agent_pos != self.end_pos
            and self.agent_pos not in self.obstacles
        ):
            return ["move forward", "spin left", "spin right"]
        return None

    def goal_achieved(self) -> bool:
        """Devuelve si el agente llegó a su meta o no."""
        return self.agent_pos == self.end_pos

    def _check_cell_type(self, cell: tuple[int, int]) -> str:
        """Devuelve el tipo de celda dada una posición en el tablero."""
        if cell == self.end_pos:  # Celda objetivo
            return "target"
        elif cell in self.obstacles:  # Obstáculo
            return "obstacle"
        elif (  # Celda normal
            cell[0] >= 0
            and cell[0] <= self.board_size[0] - 1
            and cell[1] >= 0
            and cell[1] <= self.board_size[1] - 1 
        ):
            return "blank"
        return "invalid"        

    def register_agent_action(
            self,
            action: str
    ) -> tuple[tuple[int, int, str], float]:
        """
        Registra una acción realizada por el agente, y devuelve
        su nuevo estado y su recompensa asociada a ejecutar la
        acción.

        Si el agente intenta moverse hacia afuera del tablero,
        retorna su mismo estado actual (posición + orientación).

        Returns
        -------
        tuple[tuple[int, int, str], float]
            - tuple[int, int, str]
            El nuevo estado del agente, descrito por s
            posición en x, su posición en y, y su orientación.
            - float
            La recompensa asociada con ejecutar la acción.
        """
        possible_actions = self.get_possible_agent_actions() 
        if action not in possible_actions:
            raise ValueError(
                "Agent action not allowed in current state. "
                f"Possible actions: {possible_actions}. "
                f"Got: {action}."
            )

        current_orientation_index = self.__class__.ORIENTATIONS.index(
            self.agent_orientation
        )

        # Evaluar Rotación
        if action.startswith("spin"):
            if action == "spin right":
                new_orientation_index = (
                    current_orientation_index + 1
                    if current_orientation_index < 3
                    else 0  # vuelve al primer elemento para girar a la derecha
                )
            elif action == "spin left":
                new_orientation_index = (
                    current_orientation_index -1
                    if current_orientation_index > 0
                    else 3  # vuelve al último elemento para girar a la izquierda
                )
            self.agent_orientation = self.__class__.ORIENTATIONS[new_orientation_index]

            cell_type = self._check_cell_type(self.agent_pos)
            reward = self.__class__.REWARDS[cell_type]
            new_state = (
                self.agent_pos[0],
                self.agent_pos[1],
                self.agent_orientation
            )

        else:  # action = move forward
            move: tuple[int, int] = self.__class__.ORIENTATION_MOVEMENT_MAPPINGS[
                self.agent_orientation
            ]
            new_pos = (
                self.agent_pos[0] + move[0],
                self.agent_pos[1] + move[1]
            )
            # Revisar que la nueva posición esté dentro del tablero,
            # de lo contrario conserva su posición actual
            cell_type = self._check_cell_type(new_pos)
            if cell_type == "invalid":
                new_pos = self.agent_pos
                cell_type = self._check_cell_type(new_pos)

            self.agent_pos = new_pos
            reward = self.__class__.REWARDS[cell_type]
            new_state = (
                self.agent_pos[0],
                self.agent_pos[1],
                self.agent_orientation
            )

        # Mover los obstáculos tras movimiento del agente
        # (a menos de que se encuentre en un nodo terminal)
        if self.get_possible_agent_actions() is not None:
            self._place_obstacles()

        return new_state, reward

    def reset_env(self) -> None:
        """Reinicia la posición del agente y de los obstáculos."""
        self.agent_pos = self.start_pos
        self.agent_orientation = random.choice(self.__class__.ORIENTATIONS)
        self.obstacles = None
        self._place_obstacles()

    def get_agent_state(self) -> tuple[int, int, str]:
        """Devuelve el estado actual del agente (x, y, o)."""
        return self.agent_pos[0], self.agent_pos[1], self.agent_orientation
