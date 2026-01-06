import torch
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch, pad_idx):
    """
    batch: list of (image_tensor, caption_tensor)
    Returns:
      images: (B,C,H,W)
      captions: (B, max_len)
      lengths: list[int] before padding
    """
    images, captions = zip(*batch)
    images = torch.stack(images, dim=0)
    lengths = [len(c) for c in captions]
    captions = pad_sequence(captions, batch_first=True, padding_value=pad_idx)
    return images, captions, lengths

