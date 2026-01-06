from collections import Counter
import nltk

# Make sure punkt tokenizer is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class Vocabulary:
    PAD = "<PAD>"
    SOS = "<SOS>"
    EOS = "<EOS>"
    UNK = "<UNK>"

    def __init__(self, freq_threshold=5):
        self.freq_threshold = freq_threshold
        self.word2idx = {self.PAD:0, self.SOS:1, self.EOS:2, self.UNK:3}
        self.idx2word = {0:self.PAD, 1:self.SOS, 2:self.EOS, 3:self.UNK}

    def __len__(self):
        return len(self.word2idx)

    def tokenize(self, text):
        return nltk.tokenize.word_tokenize(text.lower().strip())

    def build_vocab(self, sentence_list):
        freqs = Counter()
        for s in sentence_list:
            freqs.update(self.tokenize(s))
        idx = len(self.word2idx)
        for word, cnt in freqs.items():
            if cnt >= self.freq_threshold and word not in self.word2idx:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1

    def numericalize(self, text):
        return [self.word2idx.get(tok, self.word2idx[self.UNK]) for tok in self.tokenize(text)]

