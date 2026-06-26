from src.vocabulary import Vocabulary
vocab = Vocabulary()
text = "Hello, World!"
encoded = vocab.encode(text)
print("Encoded:", encoded)
decoded = vocab.decode(encoded)
print("Decoded:", decoded)