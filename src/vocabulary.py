class Vocabulary:
    def __init__(self):

        chars = (
            "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789"
            ".,!?'-"
        )

        self.char_to_idx = {
            char: idx + 1
            for idx, char in enumerate(chars)
        }

        self.idx_to_char = {
            idx: char
            for char, idx in self.char_to_idx.items()
        }

        self.blank_idx = 0
    def encode(self, text):
        return [
            self.char_to_idx[c]
            for c in text
            if c in self.char_to_idx
        ]
    def decode(self, indices):
        return "".join(
            self.idx_to_char[i]
            for i in indices
            if i in self.idx_to_char
        )