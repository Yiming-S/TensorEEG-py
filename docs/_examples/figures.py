"""Draw figures from the exact arrays produced by each documentation example."""

import io
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, AMBER, INK = "#24598e", "#b8863b", "#1c1d1f"


def svg(draw, space):
    with plt.rc_context({
        "svg.hashsalt": "tensoreeg", "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#cfd5dc", "axes.titlecolor": INK,
        "axes.titleweight": "bold", "axes.titlesize": 11,
        "xtick.color": "#525961", "ytick.color": "#525961",
        "xtick.major.size": 0, "ytick.major.size": 0,
    }):
        fig = draw(space)
        stream = io.BytesIO()
        fig.savefig(stream, format="svg", metadata={"Date": None}, bbox_inches="tight")
        plt.close(fig)
    return stream.getvalue()


def size(data):
    width, height = re.search(rb'width="([\d.]+)pt" height="([\d.]+)pt"', data).groups()
    return round(float(width) * 4 / 3), round(float(height) * 4 / 3)


def mixup(space):
    x, mix = space["anchors"], space["mix"]
    i, j = mix["anchor"][0], mix["trace"]["partner"][0]
    matrices = [x[i], mix["cov"][0], x[j]]
    limit = np.max(np.abs(matrices))
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.65), layout="constrained")
    for ax, matrix, title in zip(axes, matrices, (f"Anchor {i}", "G2 sample", f"Partner {j}")):
        picture = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    fig.colorbar(picture, ax=axes, orientation="horizontal", shrink=0.65, aspect=38)
    return fig


def traces(space):
    trial = space["eeg"][:, :, 0]
    t = np.arange(len(trial)) / space["sim"]["params"]["fs"]
    z = (trial - trial.mean(axis=0)) / trial.std(axis=0)
    fig, ax = plt.subplots(figsize=(6.8, 3.1), layout="constrained")
    for channel, values in enumerate(z.T):
        ax.plot(t, values - 6 * channel, color=BLUE, lw=1)
    ax.set_yticks(-6 * np.arange(trial.shape[1]), [f"Ch {i}" for i in range(trial.shape[1])])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Time (s)")
    return fig


def distances(space):
    results = space["results"]
    y = np.arange(len(results))
    fig, ax = plt.subplots(figsize=(6.5, 2.8), layout="constrained")
    ax.barh(y - .18, [v["log_euclidean"] for v in results.values()], .32, color=BLUE, label="To reference")
    ax.barh(y + .18, [v["anchor_perturbation"] for v in results.values()], .32, color=AMBER, label="To anchor")
    ax.set_yticks(y, list(results))
    ax.invert_yaxis()
    ax.set_xlabel("Normalized log-Euclidean distance")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
    return fig
