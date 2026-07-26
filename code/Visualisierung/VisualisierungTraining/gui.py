import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox

from loader import load_json
from plotter import plot_histories

from pathlib import Path


class App:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
    REPORT_FOLDER = PROJECT_ROOT / "reports+configs" / "reports"

    def __init__(self):

        self.root = tk.Tk()
        self.root.title("Training History Visualizer")
        self.root.geometry("700x500")

        self.histories = []

        tk.Button(
            self.root,
            text="JSON-Dateien auswählen",
            command=self.open_files
        ).pack(pady=10)

        self.file_list = tk.Listbox(
            self.root,
            width=80,
            height=8
        )

        self.file_list.pack()

        tk.Label(
            self.root,
            text="Metriken"
        ).pack(pady=(15, 5))

        self.metrics_frame = tk.Frame(self.root)
        self.metrics_frame.pack()

        self.metric_vars = {}

        tk.Button(
            self.root,
            text="Diagramm anzeigen",
            command=self.show_plot
        ).pack(pady=20)

    def open_files(self):

        files = filedialog.askopenfilenames(
            title="JSON-Dateien auswählen",
            initialdir=self.REPORT_FOLDER,
            filetypes=[("JSON Dateien", "*.json")]
        )

        """files = filedialog.askopenfilenames(
            filetypes=[("JSON", "*.json")]
        ) """

        if not files:
            return

        self.histories.clear()

        self.file_list.delete(0, tk.END)

        for widget in self.metrics_frame.winfo_children():
            widget.destroy()

        self.metric_vars.clear()

        all_metrics = set()

        for file in files:

            history = load_json(file)

            self.histories.append(history)

            self.file_list.insert(tk.END, history["name"])

            all_metrics.update(history["metrics"].keys())

        for metric in sorted(all_metrics):

            var = tk.BooleanVar(value=True)

            cb = tk.Checkbutton(
                self.metrics_frame,
                text=metric,
                variable=var
            )

            cb.pack(anchor="w")

            self.metric_vars[metric] = var

    def show_plot(self):

        if len(self.histories) == 0:

            messagebox.showwarning(
                "Hinweis",
                "Keine Datei geladen."
            )

            return

        metrics = []

        for metric, var in self.metric_vars.items():

            if var.get():
                metrics.append(metric)

        if len(metrics) == 0:

            messagebox.showwarning(
                "Hinweis",
                "Keine Metrik ausgewählt."
            )

            return

        plot_histories(
            self.histories,
            metrics
        )

    def run(self):

        self.root.mainloop()