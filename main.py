import argparse

from src.predict import predict
from src.train import train
from gui.app import HandwritingRecognitionApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Handwritten Text Recognition project entry point."
    )
    parser.add_argument(
        "mode",
        choices=["train", "predict", "gui"],
        help="Operation mode: train, predict, or gui.",
    )
    parser.add_argument(
        "--image-path",
        type=str,
        default=None,
        help="Path to an input image for prediction mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "train":
        train()
    elif args.mode == "predict":
        if args.image_path is None:
            raise ValueError("--image-path is required for prediction mode.")
        prediction = predict(args.image_path)
        print(f"Predicted text: {prediction}")
    elif args.mode == "gui":
        app = HandwritingRecognitionApp()
        app.run()
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
