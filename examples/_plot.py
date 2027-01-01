"""Drawing helpers shared by the examples. Needs matplotlib: pip install "seascansim[examples]"."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator

CLASSES = ListedColormap(["#e3c98f", "#b08a5b", "#54596b", "#7d9a78"])
NAMES = ["sand", "mixed", "rock", "mud"]


def output(default):
    """File name from the command line, or the default."""
    return sys.argv[1] if len(sys.argv) > 1 else default


def whole(a):
    """Port and starboard side by side, as on a sonar display: far port on the left, far starboard on the right."""
    return np.concatenate([a[:, 0, ::-1], a[:, 1]], 1)


def sonar(ax, image, along_m, title="", span_db=36.0, columns=800):
    """Echo level in dB. Samples are averaged in power to the size of a screen pixel, otherwise plotting aliases the speckle.
    The far noise and the water column are shown as they are; only the median level is taken out."""
    p = whole(image.amplitude.astype(float) ** 2)
    k = max(1, p.shape[1] // columns)
    p = p[:, : p.shape[1] // k * k].reshape(len(p), -1, k).mean(-1)
    db = 10 * np.log10(np.maximum(p, 1e-30))
    lit = np.median(db[~whole(image.shadow)[:, : p.shape[1] * k : k]])
    r = float(image.slant_range[-1])
    h = ax.imshow(db - lit, cmap="copper", vmin=-0.55 * span_db, vmax=0.45 * span_db, extent=(-r, r, 0, along_m), origin="lower", aspect="auto")
    ax.set(title=title, xlabel="Slant range, port to starboard (m)", ylabel="Along track (m)")
    return h


def labels(ax, image, along_m, title="Label of every pixel"):
    a = whole(image.label).astype(float)
    a[a == 255] = np.nan
    r = float(image.slant_range[-1])
    h = ax.imshow(a, cmap=CLASSES, vmin=-0.5, vmax=3.5, extent=(-r, r, 0, along_m), origin="lower", aspect="auto", interpolation="nearest")
    ax.set(title=title, xlabel="Slant range, port to starboard (m)", facecolor="#101014")
    return h


def depth(ax, world, track=None, title="Depth map"):
    z = world.depth + (0 if world.objects is None else world.objects)
    w = world.cell_m
    h = ax.imshow(z, cmap="viridis", extent=(world.x0, world.x0 + z.shape[1] * w, world.y1 - z.shape[0] * w, world.y1))
    if track is not None:
        ax.plot(track.x, track.y, color="white", lw=1.5)
        ax.annotate("", (track.x[-1], track.y[-1]), (track.x[-8], track.y[-8]), arrowprops=dict(arrowstyle="->", color="white", lw=1.5))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(4))
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.set(title=title, xlabel="East (m)", ylabel="North (m)")
    return h


def save(fig, path, dpi=110):
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print("saved", path)
