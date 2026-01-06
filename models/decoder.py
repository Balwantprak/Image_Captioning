import torch
import torch.nn as nn
import torch.nn.functional as F

class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1, dropout=0.0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.linear = nn.Linear(hidden_size, vocab_size)
        self.hidden_size = hidden_size

    def forward(self, features, captions):
        """
        features: (B, embed_size)
        captions: (B, T) full sequence incl SOS/EOS
        We teacher-force using captions[:, :-1]
        """
        embeddings = self.embed(captions[:, :-1])             # (B, T-1, E)
        features = features.unsqueeze(1)                       # (B, 1, E)
        inputs = torch.cat((features, embeddings), dim=1)      # (B, T, E)
        hiddens, _ = self.lstm(inputs)                         # (B, T, H)
        outputs = self.linear(hiddens)                         # (B, T, V)
        return outputs

    def sample(self, features, vocab, max_len=20):
        """
        Greedy caption generation.
        Returns list of tokens (strings, excluding SOS, stopping at EOS).
        """
        sampled_ids = []
        inputs = features.unsqueeze(1)  # (1,1,E) if single image
        states = None
        for _ in range(max_len):
            hiddens, states = self.lstm(inputs, states)  # (1,1,H)
            outputs = self.linear(hiddens.squeeze(1))    # (1,V)
            _, predicted = outputs.max(1)
            pred_id = predicted.item()
            if pred_id == vocab.word2idx[vocab.EOS]:
                break
            sampled_ids.append(pred_id)
            inputs = self.embed(predicted).unsqueeze(1)
        # Convert to tokens
        words = [vocab.idx2word.get(i, vocab.UNK) for i in sampled_ids]
        return words

