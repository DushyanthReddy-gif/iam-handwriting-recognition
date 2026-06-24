# iam-handwriting-recognition
An end-to-end Handwritten Text Recognition (HTR/OCR) project built from scratch using Python, PyTorch, OpenCV, and the IAM Words Dataset. The project includes dataset parsing, image preprocessing, vocabulary encoding, custom batching, and will be extended with CNN-BiLSTM-CTC architecture for handwriting recognition.
## Project Structure

```text
handwriting-recognition/
│
├── data/
│   ├── raw/
│   ├── labels/
│   └── processed/
│
├── src/
│   ├── dataset.py
│   ├── preprocess.py
│   ├── vocabulary.py
│   └── collate.py
│
├── tests/
│
├── models/
├── gui/
├── notebooks/
│
├── main.py
└── requirements.txt
```
## Current Progress

### Completed

- Dataset parsing from IAM Words Dataset
- Image loading pipeline
- Image preprocessing
- Tensor conversion
- Vocabulary encoding/decoding
- Custom collate function
- Dynamic label padding
- DataLoader integration

### Upcoming

- CNN Feature Extractor
- BiLSTM Sequence Model
- CTC Loss Integration
- Training Pipeline
- Inference Pipeline
- GUI Application
