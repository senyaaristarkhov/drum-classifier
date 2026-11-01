import os
import subprocess
import threading
import tkinter as tk
from tkinter import ttk

import mistakes
from mistakes import evaluate
from player import Player
from plots import PlotWindow

ALL = "Все"


class MistakesTab(ttk.Frame):
    """Tab with the misclassified test samples of one model."""

    COLUMNS = {
        "name":       ("Файл", 340, "w"),
        "label":      ("Истинный", 100, "center"),
        "pred":       ("Предсказан", 100, "center"),
        "confidence": ("Уверенность", 100, "center"),
    }

    METRIC_COLUMNS = {
        "class":     ("Класс", 100, "w"),
        "precision": ("Precision", 72, "center"),
        "recall":    ("Recall", 64, "center"),
        "f1":        ("F1", 56, "center"),
        "support":   ("N", 48, "center"),
    }

    def __init__(self, master, result, set_name, player, set_status):
        super().__init__(master, padding=10)
        self.result = result
        self.set_name = set_name
        self.player = player
        self.set_status = set_status
        self.sort_column, self.sort_reverse = "confidence", True

        self._build_filters()
        panes = ttk.PanedWindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True)
        panes.add(self._build_table(panes), weight=3)
        panes.add(self._build_metrics(panes), weight=1)
        self._build_controls()
        self.refresh()

    def _build_filters(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 8))

        macro_f1 = self.result.metrics.at["macro avg", "f1"]
        ttk.Label(bar, text=f"Accuracy: {self.result.accuracy:.3f}    Macro F1: {macro_f1:.3f}",
                  font=("Segoe UI", 11, "bold")).pack(side="left")
        ttk.Button(bar, text="Графики", command=self.show_plots).pack(side="left", padx=(16, 0))

        classes = self.result.classes
        self.label_var = tk.StringVar(value=ALL)
        self.pred_var = tk.StringVar(value=ALL)
        for text, var in (("Предсказан:", self.pred_var), ("Истинный:", self.label_var)):
            box = ttk.Combobox(bar, textvariable=var, values=[ALL] + classes,
                               state="readonly", width=12)
            box.pack(side="right")
            box.bind("<<ComboboxSelected>>", lambda e: self.refresh())
            ttk.Label(bar, text=text).pack(side="right", padx=(12, 4))

    def _build_table(self, master):
        frame = ttk.Frame(master)

        self.tree = ttk.Treeview(frame, columns=list(self.COLUMNS), show="headings",
                                 selectmode="browse")
        for col, (title, width, anchor) in self.COLUMNS.items():
            self.tree.heading(col, text=title, command=lambda c=col: self.sort_by(c))
            self.tree.column(col, width=width, anchor=anchor, stretch=(col == "name"))
        self.tree.tag_configure("odd", background="#f3f3f3")

        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.tree.bind("<<TreeviewSelect>>", lambda e: self.play_selected())
        self.tree.bind("<space>", lambda e: self.play_selected())
        self.tree.bind("<Double-1>", lambda e: self.show_in_explorer())
        return frame

    def _build_metrics(self, master):
        frame = ttk.Frame(master, padding=(8, 0, 0, 0))
        metrics = ttk.Treeview(frame, columns=list(self.METRIC_COLUMNS), show="headings",
                               selectmode="browse")
        for col, (title, width, anchor) in self.METRIC_COLUMNS.items():
            metrics.heading(col, text=title)
            metrics.column(col, width=width, anchor=anchor, stretch=False)
        metrics.tag_configure("total", font=("Segoe UI", 9, "bold"))
        metrics.tag_configure("empty", foreground="#999")

        for cls, row in self.result.metrics.iterrows():
            tags = ("total",) if cls == "macro avg" else ("empty",) if row["support"] == 0 else ()
            metrics.insert("", "end", iid=cls, tags=tags, values=(
                cls, f"{row['precision']:.2f}", f"{row['recall']:.2f}", f"{row['f1']:.2f}",
                int(row["support"]),
            ))
        metrics.pack(fill="both", expand=True)
        ttk.Label(frame, text="Клик по классу — показать его ошибки",
                  foreground="#666").pack(fill="x", pady=(4, 0))

        metrics.bind("<<TreeviewSelect>>", lambda e: self.filter_class(metrics.selection()))
        return frame

    def filter_class(self, selection):
        cls = selection[0] if selection else ALL
        self.label_var.set(ALL if cls == "macro avg" else cls)
        self.pred_var.set(ALL)
        self.refresh()

    def show_plots(self):
        PlotWindow(self, self.result, self.set_name)

    def _build_controls(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(8, 0))

        ttk.Button(bar, text="▶ Играть", command=self.play_selected).pack(side="left")
        ttk.Button(bar, text="■ Стоп", command=self.player.stop).pack(side="left", padx=4)
        ttk.Button(bar, text="Показать в проводнике",
                   command=self.show_in_explorer).pack(side="left")
        self.count_label = ttk.Label(bar, foreground="#666")
        self.count_label.pack(side="right")

        self.path_var = tk.StringVar()
        ttk.Label(self, textvariable=self.path_var, foreground="#666").pack(fill="x", pady=(6, 0))

    def refresh(self):
        df = self.result.mistakes
        if self.label_var.get() != ALL:
            df = df[df["label"] == self.label_var.get()]
        if self.pred_var.get() != ALL:
            df = df[df["pred"] == self.pred_var.get()]

        df = df.sort_values(self.sort_column, ascending=not self.sort_reverse)

        self.tree.delete(*self.tree.get_children())
        for i, (idx, row) in enumerate(df.iterrows()):
            self.tree.insert("", "end", iid=str(idx), tags=("odd",) if i % 2 else (), values=(
                row["name"], row["label"], row["pred"], f"{row['confidence']:.0%}",
            ))

        for col, (title, _, _) in self.COLUMNS.items():
            arrow = (" ▼" if self.sort_reverse else " ▲") if col == self.sort_column else ""
            self.tree.heading(col, text=title + arrow)
        self.count_label.config(text=f"Ошибок: {len(df)} из {len(self.result.mistakes)}")

    def sort_by(self, column):
        if column == self.sort_column:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_column, self.sort_reverse = column, column == "confidence"
        self.refresh()

    def selected_path(self):
        sel = self.tree.selection()
        return self.result.mistakes.at[int(sel[0]), "path"] if sel else None

    def play_selected(self):
        path = self.selected_path()
        if not path:
            return
        self.path_var.set(path)
        try:
            self.player.play(path)
            self.set_status("")
        except Exception as e:
            self.set_status(f"Не удалось воспроизвести: {e}")

    def show_in_explorer(self):
        path = self.selected_path()
        if path:
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"Ошибки классификатора — {mistakes.DATASET}, признаки: {mistakes.KIND}")
        self.geometry("1150x640")
        self.minsize(800, 420)

        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Treeview", rowheight=24)

        self.player = Player()
        self.results = {}
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        top = ttk.Frame(self, padding=(10, 8, 10, 0))
        top.pack(fill="x")
        ttk.Label(top, text="Тестовый набор:").pack(side="left")
        self.set_var = tk.StringVar()
        self.set_box = ttk.Combobox(top, textvariable=self.set_var, state="disabled", width=16)
        self.set_box.pack(side="left", padx=(6, 0))
        self.set_box.bind("<<ComboboxSelected>>", lambda e: self.show_set())

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=(6, 0))
        self.notebook.bind("<<NotebookTabChanged>>", lambda e: self.player.stop())

        self.status_var = tk.StringVar(value="Загрузка...")
        ttk.Label(self, textvariable=self.status_var, padding=(10, 4)).pack(fill="x")

        threading.Thread(target=self.train, daemon=True).start()

    def set_status(self, text):
        self.after(0, self.status_var.set, text)

    def train(self):
        try:
            results = evaluate(progress=self.set_status)
        except Exception as e:
            self.set_status(f"Ошибка обучения: {e}")
            return
        self.after(0, self.show_results, results)

    def show_results(self, results):
        self.results = results
        self.set_box.config(values=list(results), state="readonly")
        self.set_box.current(0)
        self.show_set()
        self.status_var.set("Готово. Клик по строке — прослушать, двойной клик — открыть в проводнике.")

    def show_set(self):
        self.player.stop()
        current = self.notebook.index("current") if self.notebook.tabs() else 0
        for tab in self.notebook.tabs():
            self.nametowidget(tab).destroy()
        for result in self.results[self.set_var.get()]:
            tab = MistakesTab(self.notebook, result, self.set_var.get(), self.player, self.set_status)
            self.notebook.add(tab, text=f"  {result.name}  ")
        self.notebook.select(current)

    def on_close(self):
        self.player.close()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
