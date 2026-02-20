import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import Robot as rb
import Pollution as pl

pollution = pl.pollution(60, 60, 1.59, 20)
r = rb.robot(16000, 16000)
gp = r.build_group(4)
gp.calculate_baseline()

size = 20000
resolution = 100

x = np.linspace(-1, size, resolution)
y = np.linspace(-1, size, resolution)
X, Y = np.meshgrid(x, y)
Z = np.full_like(X, 0)
C = pollution(X, Y, Z)

fig, ax = plt.subplots(figsize=(12, 8))
cmap = plt.get_cmap("viridis")
norm = plt.Normalize(vmin=C.min(), vmax=C.max())
cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)
cbar.set_label("Concentration")

dt = 0.1
pca_axis_scale = 35.0




def update(frame):
    new_velocities = []
    for auv in gp.group:
        v_perp = auv.velPerpendicularSUSD(gp, pollution)
        v_para = auv.velParallelSUSD(gp)
        new_velocities.append(v_perp + v_para)

    for i, auv in enumerate(gp.group):
        auv.speed = new_velocities[i]
        auv.position = auv.position + auv.speed * dt

    gp.calculate_baseline()

    ax.clear()
    ax.contourf(X, Y, C, levels=20, cmap=cmap, norm=norm)


    for auv in gp.group:
        ax.plot(auv.position[0], auv.position[1], "wo", markersize=4)
        # ax.text(auv.position[0] + 4, auv.position[1] + 4, f"{auv.id}", color="white", fontsize=8)

        q_end = auv.position[:2] + auv.pca_q * pca_axis_scale
        n_end = auv.position[:2] + auv.pca_n * pca_axis_scale
        # ax.plot([auv.position[0], q_end[0]], [auv.position[1], q_end[1]], "r-", linewidth=1.4)
        # ax.plot([auv.position[0], n_end[0]], [auv.position[1], n_end[1]], "c-", linewidth=1.0)

    # baseline_start = gp.group[0].position[:2]
    # baseline_end = baseline_start + np.array(gp.current_baseline) * 60.0
    # ax.arrow(
    #     baseline_start[0],
    #     baseline_start[1],
    #     baseline_end[0] - baseline_start[0],
    #     baseline_end[1] - baseline_start[1],
    #     color="m",
    #     width=0.7,
    #     head_width=5,
    #     head_length=8,
    #     length_includes_head=True,
    # )

    ax.set_xlim(0, size )
    ax.set_ylim(0, size )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(
        f"2D Pollution Concentration (Realtime)\n"
        f"Wind Speed: {pollution.u:.2f} m/s, Direction: {np.degrees(pollution.v):.2f}°, Frame: {frame}",
        fontsize=14,
    )
    return []


# Realtime plot: display updates directly instead of rendering/saving GIF first.
anim = FuncAnimation(fig, update, frames=None, interval=80, blit=False, cache_frame_data=False)
plt.show()
