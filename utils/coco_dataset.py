import os
import torch
from torch.utils.data import Dataset
from pycocotools.coco import COCO
from PIL import Image

class CocoDataset(Dataset):
    """
    Returns: image_tensor, caption_tensor
    Uses the FIRST annotation per image (common baseline).
    You can randomize which caption you use per epoch if desired.
    """
    def __init__(self, root, annFile, vocab, transform=None):
        self.root = root
        self.coco = COCO(annFile)
        self.ids = list(self.coco.imgs.keys())
        self.vocab = vocab
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        coco = self.coco
        vocab = self.vocab
        img_id = self.ids[index]

        # Get file name
        img_info = coco.loadImgs(img_id)[0]
        path = img_info['file_name']
        image = Image.open(os.path.join(self.root, path)).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)

        # Pick one caption (first)
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        caption_str = anns[0]['caption'] if len(anns) > 0 else ""

        caption_inds = [vocab.word2idx[vocab.SOS]]
        caption_inds += vocab.numericalize(caption_str)
        caption_inds.append(vocab.word2idx[vocab.EOS])

        caption = torch.tensor(caption_inds, dtype=torch.long)
        return image, caption

