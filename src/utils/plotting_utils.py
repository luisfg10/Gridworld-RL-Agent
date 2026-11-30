"""Funciones para graficar el rendimiento del agente por episodio."""

from pathlib import Path

import matplotlib.pyplot as plt


def save_training_plots(
        episode_rewards: list[int],
        episode_steps: list[int],
        goal_achievements: list[bool],
        states_heatmap: dict[tuple[int, int, str], int],
        board_size: tuple[int, int],
        output_dir: str | Path
) -> None:
    """
    Guarda gráficos .png resumiendo el rendimiento del agente
    usando matplotlib.

    Parameters
    ----------
    episode_rewards: list[int]
        Lista con todas las recompensas acumuladas de los episodios
        de ejecución del agente.
    episode_steps: list[int]
        Lista con el total de pasos ejecutados por el agente por episodio
        hasta llegar a un estado terminal.
    goal_achievements: list[bool]
        Lista con T/F indicando si el agente logró llegar a la casilla
        objetivo en el episodio o no.
    states_heatmap: dict[tuple[int, int, str], int]
        Número de visitas por estado (x, y, orientación).
    board_size: tuple[int, int]
        Dimensiones del tablero en los ejes x e y, respectivamente.
    output_dir: str | Path
        Directorio a donde guardar las imágenes.

    Notes
    -----
    Referencias para implementación:
    https://python-graph-gallery.com/line-chart-dual-y-axis-with-matplotlib/
    https://stackoverflow.com/questions/11640243/plot-multiple-y-axes
    https://matplotlib.org/stable/gallery/images_contours_and_fields/image_annotated_heatmap.html
    https://stackoverflow.com/questions/33282368/plotting-a-2d-heatmap
    """
    # Convertir goal_achivements al formato requerido:
    # tasa de éxito por episodio + total de episodios exitosos vs. episodios
    episodes = list(range(1, len(episode_rewards) + 1))
    success_rate = []
    successful_episodes = 0
    for i in range(len(episode_rewards)):
        successful_episodes += goal_achievements[i]
        success_rate.append(100 * successful_episodes / (i + 1))

    obstacle_hit_rate = [100 - rate for rate in success_rate]

    # Crear el directorio para almacenar las imágenes
    plots_dir = Path(output_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------------
    # 1. Graficar recompensas vs. tasa de éxito en episodios
    figure, axis = plt.subplots()
    reward_line, = axis.plot(
        episodes,
        episode_rewards,
        label="Recompensas totales"
    )
    axis.set(xlabel="Episodio", ylabel="Recompensa")
    # Definir las escalas de cada métrica
    rate_axis = axis.twinx()
    success_line, = rate_axis.plot(
        episodes, success_rate, color="tab:orange", label="Tasa acumulada de éxitos"
    )
    rate_axis.set_ylabel("% Éxitos")

    figure.suptitle("Recompensas totales y tasa de éxito por episodio")
    figure.legend(
        [reward_line, success_line],
        [reward_line.get_label(), success_line.get_label()],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2
    )
    # Espacio para la layenda
    figure.tight_layout(rect=(0, 0, 1, 0.85))
    # Exportar + cerrar figura
    figure.savefig(plots_dir / "episode_rewards_and_success_rate.png")
    plt.close(figure)

    # ----------------------------------------------------------------------
    # 2. Graficar pasos totales del agente + tasa de colisión con obstáculos
    # vs. episodios
    figure, axis = plt.subplots()
    steps_line, = axis.plot(
        episodes,
        episode_steps,
        label="Pasos totales"
    )
    # Definir ejes dobles
    axis.set(xlabel="Episodio", ylabel="Pasos totales")
    rate_axis = axis.twinx()
    obstacle_line, = rate_axis.plot(
        episodes,
        obstacle_hit_rate,
        color="tab:red",
        label="Tasa acumulada de choque con obstáculos"
    )
    rate_axis.set_ylabel("% de choques")
    figure.suptitle("Pasos totales y tasa de choques por episodio")
    figure.legend(
        [steps_line, obstacle_line],
        [steps_line.get_label(), obstacle_line.get_label()],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2
    )
    figure.tight_layout(rect=(0, 0, 1, 0.85))
    figure.savefig(plots_dir / "episode_steps_and_obstacle_hit_rate.png")
    plt.close(figure)

    # ----------------------------------------------------------------------
    # 3. Mapa de calor con las visitas a cada casilla del tablero
    board_width, board_height = board_size
    cell_visits = [  # Iniciar lista anidada con los valores por celda
        [0 for _ in range(board_width)]
        for _ in range(board_height)
    ]
    # Solo contar visitas por posición, no por orientación
    for (x, y, _), visits in states_heatmap.items():
        cell_visits[y][x] += visits

    figure, axis = plt.subplots(  # escalar dinámicamente img en base al tablero
        figsize=(max(8, board_width), max(6, board_height))
    )
    axis.imshow(
        cell_visits,
        cmap="YlOrRd",
        interpolation="nearest",
        vmin=0,
        vmax=max(1, max(max(row) for row in cell_visits))
    )
    axis.set(
        title="Visitas del agente por estado",
        xlabel="x",
        ylabel="y"
    )
    axis.set_xticks(range(board_width))
    axis.set_yticks(range(board_height))
    axis.set_xticks(
        [coordinate - 0.5 for coordinate in range(board_width + 1)],
        minor=True
    )
    axis.set_yticks(
        [coordinate - 0.5 for coordinate in range(board_height + 1)],
        minor=True
    )
    axis.grid(which="minor", color="white", linewidth=1)
    axis.tick_params(which="minor", bottom=False, left=False)

    # Anotar en cada celda el total de visitas
    for y, row in enumerate(cell_visits):
        for x, visits in enumerate(row):
            if visits:  # Omitir ceros en caso de que los haya
                axis.text(x, y, str(visits), ha="center", va="center")

    figure.tight_layout()
    figure.savefig(plots_dir / "state_visitation_heatmap.png")
    plt.close(figure)