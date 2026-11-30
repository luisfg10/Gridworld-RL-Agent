# Gridworld RL Agent

## Tabla de Contenidos

- [Introducción](#introducción)
- [Archivos del repositorio](#archivos-del-repositorio)
- [Ejercicio y dinámica](#ejercicio-y-dinámica)
- [Ejecución](#ejecución)
- [Archivos de salida](#archivos-de-salida)

## Introducción

Este proyecto consiste en entrenar un agente con la técnica de aprendizaje por refuerzo de Q-learning para llegar a una meta en un tablero tipo Gridworld. El agente aprende la política óptima a partir de recompensas y combina exploración con la selección de acciones que estima más convenientes.

## Archivos del repositorio

- `main.py`: configura y ejecuta el agente y el entorno.
- `config/app_config.py`: carga las variables de configuración desde `config/.env`.
- `config/.env.template`: plantilla de variables de entorno.
- `src/agents/`: agente Q-learning y esquemas para guardar su tabla de valores.
- `src/environment/gridworld.py`: reglas y estado del tablero.
- `src/utils/`: utilidades para guardar resultados JSON y generar gráficos.
- `pyproject.toml`, `uv.lock`, `requirements.txt`: dependencias y configuración del proyecto.
- `training_cache/`: corridas guardadas; cada carpeta `run_XX` contiene una corrida.

## Descripción del ambiente

El agente se encuentra en un tablero 8 × 8, en la posición `(0, 0)` y debe llegar hasta la `(7, 7)` sin antes chocar con un obstáculo. En cada episodio comienza en la salida, con una orientación aleatoria, y puede avanzar hacia el frente o girar 90° a la izquierda o a la derecha.

El estado incluye su posición y orientación. Las casillas normales dan una recompensa de `-1`, alcanzar la casilla de llegada da `+100` y chocar con un obstáculo da `-100`. Llegar a la casilla de llegada o chocar termina el episodio. Si intenta avanzar fuera del tablero, permanece en su misma posición y orientación. Por defecto hay cinco obstáculos que pueden reubicarse aleatoriamente después de cada movimiento. El agente aprende durante varios episodios mediante Q-learning y una política epsilon-greedy con opcional decaimiento de esta variable.

## Ejecución

Se requiere Python 3.14 o superior. Desde la raíz del repositorio:

1. Instala las dependencias con una de estas opciones según tus preferencias:

   ```powershell
   python -m pip install -r requirements.txt
   ```

   ```powershell
   uv venv
   uv sync
   ```

2. Copia `config/.env.template` como `config/.env` y edita los valores si quieres cambiar la configuración predeterminada del agente. Las variables son:

   - `AGENT_EPSILON`: La tasa con la que el agente debe escoge la exploración aleatoria al moverse en el tablero. El (1 - epsilon) restante de las veces escoge la acción con mayor recompensa según su entrenamiento. (Por defecto `0.1`.)
   - `AGENT_GAMMA`: El factor de descuento asociado a las recompensas futuras derivadas de estar en el estado s_t+1 y seguir la política óptima. (Por defecto `0.9`.)
   - `AGENT_ALPHA`: La tasa de aprendizaje: este parámetro controla la importancia que se le da al aprendizaje de los episodios más recientes vs. los episodios más antiguos. Este parámetro es útil para situaciones con ambientes dinámicos en el tiempo. Sin embargo, en el ambiente actual de Gridworld puede no tener mayor relevancia ya que es estático y los obstáculos se mueven de forma aleatoria. (Por defecto `0.2`.)
   - `AGENT_USE_EPSILON_DECAY`: Si se usa o no la técnica de épsilon decay. Con esta técnica, se reduce progresivamente la tasa de exploración aleatoria del agente conforme consigue más iteraciones, con la expectativa de que dado un número suficiente de episodios logre encontrar la política óptima y no requiera de mayor exploración. (Por defecto `FALSE`.)
   - `AGENT_EPSILON_DECAY_N`: Si `AGENT_USE_EPSILON_DECAY=TRUE`, el número de episodios para evaluar la reducción de epsilon. (Por defecto `100`.)
   - `AGENT_EPSILON_DECAY_FACTOR`: Si `AGENT_USE_EPSILON_DECAY=TRUE`, el factor por el cual se multiplica epsilon para reducirlo. Debe estar entre 0 y 1, no incluyente. (Por defecto `0.1`.)
   - `N_EPISODES`: El número de episodios a ejecutar. (Por defecto `10`.)
   - `LOAD_SAVED_RUN`: En caso de ser `FALSE`, el atributo de la qtable comienza desde ceros. También se puede proveer el nombre de una corrida pasada (e.g., `run_01`), para que el entrenamiento comience desde los valores guardados en dicha iteración. (Por defecto `FALSE`.)
   - `AGENT_STATE_ACTION_UNSEEN_VALUE`: El valor inicial de una pareja (estado, acción) aún no vista por el agente (no presente en qtable). Valores altos de esta variable pueden fomentar la exploración temprana del agente. (Por defecto `5`; es opcional y no aparece en la plantilla.)

3. Ejecuta el proyecto:

   ```powershell
   python main.py
   ```

   Alternativamente, usando uv: `uv run main.py`.

## Archivos de salida

Cada ejecución que guarda resultados crea una nueva carpeta `training_cache/run_XX/`, sin sobrescribir las anteriores. Los archivos generados son:

- `qtable.json`: valores Q aprendidos para cada combinación de estado y acción; puede reutilizarse mediante `LOAD_SAVED_RUN`.
- `results.json`: parámetros del agente, configuración del entorno y resultados por episodio, incluidas recompensas, pasos y si se alcanzó la meta.
- `plots/episode_rewards_and_success_rate.png`: recompensas y tasa acumulada de éxito.
- `plots/episode_steps_and_obstacle_hit_rate.png`: pasos y tasa acumulada de episodios terminados por choque con obstáculos.
- `plots/state_visitation_heatmap.png`: cantidad de visitas por casilla, agregadas entre las orientaciones del agente.
