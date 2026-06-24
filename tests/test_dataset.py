


from src.dataset import IAMDataset

dataset = IAMDataset("data/labels/words.txt",
         "data/raw/words")

print(f"Total Samples: {len(dataset)}")

for i in range(5):
    image, label = dataset[i]

    print(f"\nSample {i}")
    print("Label:", label)
    print("Shape:", image.shape)
    print("Min Pixel:", image.min().item())
    print("Max Pixel:", image.max().item())