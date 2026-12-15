"""Draw the two external-predictor scoring diagrams at their final printed width."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import os
OUT = Path(os.environ["SI_FIG_OUT"])
INK, MUTED, RULE = "#173244", "#435c68", "#a4b6bb"
TEAL, BLUE = "#006d68", "#305d8b"
WIDTH = 6.42

def canvas(height):
    fig = plt.figure(figsize=(WIDTH, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return fig, ax

def label(ax, x, y, text, *, color=INK, size=9.5, bold=False):
    return ax.text(x, y, text, va="top", ha="left", color=color,
                   fontsize=size, weight="bold" if bold else "normal", linespacing=1.3)

def card(ax, x, y, width, height, title, body, *, accent=TEAL, fill="#edf5f3"):
    ax.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor="none"))
    ax.plot([x, x], [y, y + height], lw=2, color=accent, solid_capstyle="butt")
    label(ax, x + .13, y + .10, title, color=accent, bold=True, size=10.5)
    label(ax, x + .13, y + .39, body)

def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", lw=1.15, color=MUTED, shrinkA=0, shrinkB=0))

def save(fig, code):
    fig.savefig(OUT / (code + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / (code + ".png"), dpi=300)
    plt.close(fig)

def secondary_structure():
    fig, ax = canvas(3.28)
    left, right, width = .07, 3.33, 3.02
    card(ax, left, .07, width, .98, "Porter 6",
         "For each head, average the output\nprobabilities of five members.")
    card(ax, right, .07, width, .98, "SPOT-1D-Single",
         "Average three classifiers’ logits, then\napply separate SS3 and SS8 softmaxes.")
    # Both models yield two distributions. The middle bar is shared by both paths.
    for x in (1.57, 4.84):
        arrow(ax, (x, 1.08), (x, 1.30))
    ax.add_patch(Rectangle((left, 1.32), 6.28, .40, color=INK))
    ax.text(WIDTH / 2, 1.52, "Each model supplies an SS3 and an SS8 probability vector per residue",
            color="white", fontsize=9.6, va="center", ha="center")
    for x in (1.57, 4.84):
        arrow(ax, (x, 1.74), (x, 1.96))
    card(ax, left, 1.99, width, 1.15, "Q3 from the SS3 head",
         "Choose the most probable native\nclass (H, E or C).", accent=BLUE, fill="#eff3f8")
    card(ax, right, 1.99, width, 1.15, "Q5 from SS8 probabilities",
         "Sum by group: H+I, E+B, G, T+S, C.\nChoose the highest of the five sums.",
         accent=BLUE, fill="#eff3f8")
    save(fig, "PSExternalSS")

def contacts():
    fig, ax = canvas(4.15)
    label(ax, .09, .07, "Model and inputs", color=MUTED, size=9, bold=True)
    label(ax, 3.21, .07, "Score for residue pair (i, j)", color=MUTED, size=9, bold=True)
    rows = [
        (.36, "ESM-2 native readout", "Symmetrized ESM-2 attention maps",
         "Native contact probability", "Apply average product correction, then\nthe fitted regression and sigmoid."),
        (1.27, "PCP-GC-LM", "ESM-1b features and attentions",
         "Graph score + attention score", "Average the two directions of the graph\nhead output and add row attention S(i, j)."),
        (2.18, "SPOT-Contact-LM", "ESM-1b attentions. The richest input\nalso uses sequence and SPOT-1D features",
         "Mean of six contact probabilities", "Three direct predictions plus three distance\nheads sum probabilities for bins 1–12.")
    ]
    for y, model, inputs, score, calculation in rows:
        ax.plot([.08, 6.34], [y - .06, y - .06], color=RULE, lw=.65)
        label(ax, .09, y + .06, model, color=TEAL, size=11, bold=True)
        label(ax, .09, y + .34, inputs, size=9.1)
        arrow(ax, (2.80, y + .23), (3.09, y + .23))
        label(ax, 3.21, y + .06, score, size=10.5, bold=True)
        label(ax, 3.21, y + .34, calculation, size=9.2)
    card(ax, .08, 3.18, 6.26, .86, "Rank eligible pairs within each protein and separation range",
         "AP uses the full ranking. Precision at L uses the top L pairs (L = protein length).",
         accent=BLUE, fill="#eff3f8")
    save(fig, "PSExternalContact")

if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    secondary_structure()
    contacts()
