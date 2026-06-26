"""Desktop GUI application for handwritten text recognition."""

from pathlib import Path
from typing import Optional

import customtkinter as ctk

from src.predict import predict


class HandwritingRecognitionApp(ctk.CTk):
    """Simple GUI wrapper for uploading images and displaying predictions."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Handwritten Text Recognition")
        self.geometry("520x320")

        self.upload_button = ctk.CTkButton(
            self,
            text="Upload Image",
            command=self.upload_image,
        )
        self.upload_button.pack(pady=24)

        self.predict_button = ctk.CTkButton(
            self,
            text="Predict",
            command=self.run_prediction,
            state=ctk.DISABLED,
        )
        self.predict_button.pack(pady=12)

        self.result_label = ctk.CTkLabel(self, text="Prediction result will appear here.")
        self.result_label.pack(pady=12)

        self.image_path: Optional[Path] = None

    def upload_image(self) -> None:
        """Handle image selection from the file system."""
        file_path = ctk.filedialog.askopenfilename(
            title="Select handwritten image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg")],
        )
        if file_path:
            self.image_path = Path(file_path)
            self.predict_button.configure(state=ctk.NORMAL)
            self.result_label.configure(text=f"Loaded image: {self.image_path.name}")

    def run_prediction(self) -> None:
        """Trigger prediction and display the result."""
        if self.image_path is None:
            self.result_label.configure(text="Please upload an image first.")
            return

        prediction = predict(str(self.image_path))
        self.result_label.configure(text=f"Prediction: {prediction}")

    def run(self) -> None:
        """Start the GUI event loop."""
        self.mainloop()
