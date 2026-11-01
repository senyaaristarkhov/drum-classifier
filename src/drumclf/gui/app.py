import tkinter as tk
from tkinter import ttk

from .. import config
from .mistakes_tab import MistakesTab
from .player import Player
from .results import load_results


class App(tk.Tk):
    """Ошибки моделей на тестовых наборах: вкладка на модель, выбор набора сверху."""

    def __init__(self):
        super().__init__()
        self.title(f"Ошибки классификатора — {config.EVAL_DIR}")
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
        ttk.Button(top, text="Обновить", command=self.reload).pack(side="right")

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=(6, 0))
        self.notebook.bind("<<NotebookTabChanged>>", lambda e: self.player.stop())

        self.status_var = tk.StringVar()
        ttk.Label(self, textvariable=self.status_var, padding=(10, 4)).pack(fill="x")

        self.reload()

    def set_status(self, text):
        self.status_var.set(text)

    def reload(self):
        """Перечитывает artifacts/eval — например, после drumclf eval."""
        self.results = load_results()
        if not self.results:
            self.set_box.config(values=[], state="disabled")
            self.set_status("Нет результатов: запусти drumclf train и drumclf eval.")
            return
        current = self.set_var.get()
        self.set_box.config(values=list(self.results), state="readonly")
        self.set_var.set(current if current in self.results else next(iter(self.results)))
        self.show_set()
        self.set_status("Клик по строке — прослушать, двойной клик — открыть в проводнике.")

    def show_set(self):
        self.player.stop()
        current = self.notebook.index("current") if self.notebook.tabs() else 0
        for tab in self.notebook.tabs():
            self.nametowidget(tab).destroy()
        for result in self.results[self.set_var.get()]:
            tab = MistakesTab(self.notebook, result, self.set_var.get(), self.player, self.set_status)
            self.notebook.add(tab, text=f"  {result.name}  ")
        self.notebook.select(min(current, len(self.notebook.tabs()) - 1))

    def on_close(self):
        self.player.close()
        self.destroy()


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
