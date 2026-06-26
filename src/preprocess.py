import cv2
import numpy as np
import torch


def resize_image(image, width=128, height=32):
    return cv2.resize(image, (width, height))


def normalize_image(image):
    return image.astype(np.float32) / 255.0


def preprocess_image(image):
    image = resize_image(image)
    image = normalize_image(image)

    image = torch.tensor(
        image,
        dtype=torch.float32
    )

    image = image.unsqueeze(0)

    return image