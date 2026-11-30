"""Funciones para graficar el rendimiento del agente por episodio."""

from pathlib import Path

import matplotlib.pyplot as plt


def save_training_plots(
        episode_rewards: list[int],
        episode_steps: list[int],
        goal_achievements: list[bool],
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
    output_dir: str | Path
        Directorio a donde guardar las imágenes.

    Notes
    -----
    Referencia de implementación:
    https://python-graph-gallery.com/line-chart-dual-y-axis-with-matplotlib/
    https://stackoverflow.com/questions/11640243/plot-multiple-y-axes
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

    plots_dir = Path(output_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Graficar recompensas vs. tasa de éxito en episodios
    figure, axis = plt.subplots()
    reward_line, = axis.plot(
        episodes,
        episode_rewards,
        label="Recompensas totales"
    )
    axis.set(xlabel="Episodio", ylabel="Recompensa")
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
    figure.tight_layout(rect=(0, 0, 1, 0.85))
    figure.savefig(plots_dir / "episode_rewards_and_success_rate.png")
    plt.close(figure)

    # Graficar pasos totales del agente + tasa de colisión con obstáculos
    # vs. episodios
    figure, axis = plt.subplots()
    steps_line, = axis.plot(
        episodes,
        episode_steps,
        label="Pasos totales"
    )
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