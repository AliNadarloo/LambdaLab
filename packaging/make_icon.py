"""Draw the app icon (Λ over a Smith-chart arc) as PNG and multi-size ICO."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    fig = plt.figure(figsize=(2.56, 2.56), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_alpha(0)
    ax.add_patch(matplotlib.patches.FancyBboxPatch((-1.08, -1.08), 2.16, 2.16, boxstyle="round,pad=0,rounding_size=0.32",
                                                   fc="#0b121c", ec="#24344a", lw=2))
    t = np.linspace(0, 2 * np.pi, 300)
    ax.plot(0.86 * np.cos(t), 0.86 * np.sin(t), color="#9fb2c8", lw=3)
    r = 0.43
    ax.plot(0.86 - r + r * np.cos(t), r * np.sin(t), color="#2a3b52", lw=2.5)
    th = np.linspace(0.35, 2 * np.pi - 0.35, 200)
    s = 0.84
    ax.plot(0.86 * (1 - s + s * np.cos(th)), 0.86 * s * np.sin(th), color="#ff3ea5", lw=5, solid_capstyle="round")
    ax.text(-0.02, -0.06, "Λ", ha="center", va="center", fontsize=80, color="#22d3ee", fontweight="bold")
    png = os.path.join(HERE, "lambdalab.png")
    fig.savefig(png, transparent=True)
    plt.close(fig)
    img = Image.open(png)
    img.save(os.path.join(HERE, "lambdalab.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("icon written")


if __name__ == "__main__":
    main()
