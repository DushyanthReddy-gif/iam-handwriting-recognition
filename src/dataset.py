from pathlib import Path
from torch.utils.data import Dataset
import cv2
from src.preprocess import preprocess_image

class IAMDataset(Dataset):
    def __init__(self, words_file, images_root):
        self.words_file = words_file
        self.images_root = Path(images_root)

        self.samples = []
        self._load_data()

    def _load_data(self):
        missing = 0
        ok_count = 0
        err_count = 0

        with open(self.words_file, "r", encoding="utf-8") as f:

            for line_num, line in enumerate(f, start=1):

                if line.startswith("#"):
                    continue

                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                if len(parts) < 9:
                    continue
                if parts[1] == "ok":
                    ok_count += 1
                elif parts[1] == "err":
                    err_count += 1
                image_id = parts[0]

                if parts[1] != "ok":
                    continue

                label = parts[-1]

                folder1 = image_id[:3]
                folder2 = "-".join(image_id.split("-")[:2])

                image_path = (
                    self.images_root
                    / folder1
                    / folder2
                    / f"{image_id}.png"
                )

                if image_path.exists():
                    self.samples.append(
                        (str(image_path), label)
                    )
                else:
                    missing += 1

        print("Missing images:", missing)
        print("OK:", ok_count)
        print("ERR:", err_count)
        

    def __len__(self):
        return len(self.samples)



    def __getitem__(self, idx):
        image_path, label = self.samples[idx]

        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        image = preprocess_image(image)

        return image, label