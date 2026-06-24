import torch
from src.vocabulary import Vocabulary
Vocab = Vocabulary()
def collate_fn(batch):
    images =[]
    labels =[]

    for image,label in batch:
        images.append(image)
        labels.append(label)

    images = torch.stack(images)
    #encoded labels

    encoded_labels =[]
    for label in labels:
        encoded = Vocab.encode(label)
        encoded_labels.append(encoded)
    
    #label lengths

    label_lengths = []
    for label in encoded_labels:
        label_lengths.append(len(label))
    max_label_length = max(label_lengths)

    padded_labels = []
    for i in range(len(encoded_labels)):
        label = encoded_labels[i]
        padded_label = label + [0] * (max_label_length - len(label))
        padded_labels.append(padded_label)

    padded_labels = torch.tensor(padded_labels, dtype=torch.long)
    return images, padded_labels, label_lengths