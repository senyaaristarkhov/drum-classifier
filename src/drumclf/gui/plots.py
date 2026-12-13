import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix

TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
METRIC_COLORS = {"precision": "#2a78d6", "recall": "#eb6834", "f1": "#1baf7a"}
BLUES = LinearSegmentedColormap.from_list(
    "blues", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


class PlotWindow(tk.Toplevel):
    """Confusion matrix + per-class precision / recall / F1 for one model."""

    def __init__(self, master, result, set_name):
        super().__init__(master)
        self.result = result
        self.title(f"{result.name} — {set_name}")
        self.geometry("1150x560")
        self.configure(background=SURFACE)

        self.normalize = tk.BooleanVar(value=False)
        bar = ttk.Frame(self, padding=(10, 6))
        bar.pack(side="top", fill="x")
        ttk.Checkbutton(bar, text="Матрица в долях (по строкам)", variable=self.normalize,
                        command=self.draw).pack(side="left")

        self.figure = Figure(figsize=(11.5, 5), dpi=100, facecolor=SURFACE)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.draw()

    def draw(self):
        self.figure.clear()
        cm_ax, bar_ax = self.figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.1, 1]})
        self._confusion(cm_ax)
        self._metrics(bar_ax)
        self.figure.tight_layout(pad=1.5, w_pad=3)
        self.canvas.draw()

    def _confusion(self, ax):
        classes = self.result.classes
        cm = confusion_matrix(self.result.y_true, self.result.y_pred, labels=classes).astype(float)
        if self.normalize.get():
            rows = cm.sum(axis=1, keepdims=True)
            cm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)

        ax.imshow(cm, cmap=BLUES, vmin=0)
        top = cm.max() or 1
        for (i, j), v in np.ndenumerate(cm):
            if v == 0:
                continue
            text = f"{v:.2f}" if self.normalize.get() else f"{int(v)}"
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
                    color="white" if v > top * 0.55 else TEXT)

        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Предсказан", color=TEXT_MUTED)
        ax.set_ylabel("Истинный", color=TEXT_MUTED)
        ax.set_title("Матрица ошибок", loc="left", color=TEXT, fontsize=11)
        ax.tick_params(colors=TEXT_MUTED, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    def _metrics(self, ax):
        m = self.result.metrics
        m = m[m["support"] > 0]
        rows = list(m.index)[::-1]  # top to bottom in the same order as the table
        y = np.arange(len(rows))
        height = 0.26

        for k, (metric, color) in enumerate(METRIC_COLORS.items()):
            values = m.loc[rows, metric].to_numpy()
            ax.barh(y + (1 - k) * height, values, height=height - 0.04, color=color,
                    label=metric, edgecolor=SURFACE, linewidth=1)

        ax.set_yticks(y, [f"{r}  (n={int(m.at[r, 'support'])})" for r in rows])
        ax.set_xlim(0, 1)
        ax.set_title("Precision / Recall / F1 по классам", loc="left", color=TEXT, fontsize=11)
        ax.legend(loc="upper center", frameon=False, ncols=3, bbox_to_anchor=(0.5, -0.08), fontsize=9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_MUTED, length=0)
        ax.set_facecolor(SURFACE)
        for spine in ax.spines.values():
            spine.set_visible(False)
