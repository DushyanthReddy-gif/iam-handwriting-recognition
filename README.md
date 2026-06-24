# Handwritten Text Recognition

A modular Python project scaffold for handwritten text recognition using PyTorch. This repository provides a production-style architecture for dataset handling, preprocessing, training, prediction, and a simple desktop GUI.

## Architecture

- `data/` - raw, processed, and label storage.
- `src/` - main application modules: dataset, preprocessing, model, training, prediction, utilities, and configuration.
- `models/` - model checkpoints and serialized artifacts.
- `gui/` - desktop application frontend.
- `tests/` - unit test skeletons.
- `notebooks/` - exploratory analysis and prototype notebooks.

## Dataset

This scaffold is designed for the IAM Handwriting Dataset. It uses a placeholder `IAMDataset` class that can be extended to load IAM images and transcription labels.

## Installation

1. Create a Python virtual environment:
```bash
python -m venv venv
```

2. Activate the environment:
- Windows:
```powershell
venv\Scripts\Activate.ps1
```
- macOS / Linux:
```bash
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

- Run training:
```bash
python main.py train
```

- Run prediction:
```bash
python main.py predict --image-path path/to/image.png
```

- Launch GUI:
```bash
python main.py gui
```

## Future Improvements

- Add complete IAM dataset loader.
- Implement CRNN training and decoding.
- Add data augmentation and richer preprocessing.
- Improve GUI with live preview and batch prediction.
- Add model versioning and experiment tracking.
