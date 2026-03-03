from tkinter import *
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import os
from test_png import predict_image

class DigitApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Digit Predictor")
        self.root.geometry("750x620")
        self.root.resizable(False, False)
        self.root.configure(bg="#0f172a")

        self.file_path = None
        self.image_ref = None
        self.canvas_plot = None

        self.build_ui()

    def build_ui(self):
        header = Label(
            self.root,
            text="Digit Predictor",
            font=("Helvetica", 22, "bold"),
            bg="#0f172a",
            fg="#e2e8f0"
        )
        header.pack(pady=20)

        main_frame = Frame(self.root, bg="#0f172a")
        main_frame.pack()

        self.image_frame = Frame(
            main_frame,
            width=220,
            height=220,
            bg="#1e293b"
        )
        self.image_frame.grid(row=0, column=0, padx=30)
        self.image_frame.pack_propagate(False)

        self.image_label = Label(self.image_frame, bg="#1e293b")
        self.image_label.pack(expand=True)

        self.plot_frame = Frame(
            main_frame,
            width=400,
            height=300,
            bg="#0f172a"
        )
        self.plot_frame.grid(row=0, column=1)
        self.plot_frame.pack_propagate(False)

        self.status_label = Label(
            self.root,
            text="No image selected",
            font=("Helvetica", 11),
            bg="#0f172a",
            fg="#64748b"
        )
        self.status_label.pack(pady=10)

        btn_frame = Frame(self.root, bg="#0f172a")
        btn_frame.pack(pady=15)

        open_btn = Button(
            btn_frame,
            text="Open",
            command=self.open_image,
            font=("Helvetica", 11, "bold"),
            bg="#38bdf8",
            fg="#0f172a",
            width=12,
            pady=6
        )
        open_btn.grid(row=0, column=0, padx=15)

        predict_btn = Button(
            btn_frame,
            text="Predict",
            command=self.predict,
            font=("Helvetica", 11, "bold"),
            bg="#4ade80",
            fg="#0f172a",
            width=12,
            pady=6
        )
        predict_btn.grid(row=0, column=1, padx=15)

    def open_image(self):
        file = filedialog.askopenfile(
            initialdir=os.getcwd(),
            title="Select Image",
            filetypes=(("PNG Files", "*.png"), ("All Files", "*.*"))
        )
        if not file:
            return

        self.file_path = file.name
        img = Image.open(self.file_path).resize((200, 200))
        self.image_ref = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.image_ref)
        self.status_label.config(text="Image loaded", fg="#4ade80")

    def predict(self):
        if not self.file_path:
            messagebox.showwarning("Warning", "Load an image first")
            return

        pred, probs = predict_image(self.file_path)
        self.status_label.config(text=f"Prediction: {pred}", fg="#38bdf8")

        fig = plt.Figure(figsize=(4, 3), dpi=100)
        ax = fig.add_subplot(111)
        bars = ax.bar(range(10), probs)
        bars[pred].set_color("#4ade80")
        ax.set_xticks(range(10))
        ax.set_xlabel("Digit")
        ax.set_ylabel("Probability")
        ax.set_title(f"Predicted: {pred}")

        if self.canvas_plot:
            self.canvas_plot.get_tk_widget().destroy()

        self.canvas_plot = FigureCanvasTkAgg(fig, master=self.plot_frame)
        self.canvas_plot.draw()
        self.canvas_plot.get_tk_widget().pack()

root = Tk()
app = DigitApp(root)
root.mainloop()