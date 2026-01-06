import os
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

import config
from models.encoder import EncoderCNN
from models.decoder import DecoderRNN
from utils.vocabulary import Vocabulary
from utils.coco_dataset import CocoDataset
from utils.collate import collate_fn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_vocab_from_coco(ann_file, freq_threshold):
    from pycocotools.coco import COCO
    coco = COCO(ann_file)
    all_caps = []
    for img_id in coco.imgs:
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        for a in anns:
            all_caps.append(a["caption"])
    vocab = Vocabulary(freq_threshold=freq_threshold)
    vocab.build_vocab(all_caps)
    return vocab

def main():
    # ----- Build vocab -----
    print("Building vocabulary (this may take a minute)...")
    vocab = build_vocab_from_coco(config.TRAIN_ANN_FILE, config.FREQ_THRESHOLD)
    print(f"Vocab size: {len(vocab)}")

    # ----- Data transforms -----
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
    ])

    # ----- Dataset & Loader -----
    train_dataset = CocoDataset(
        root=config.TRAIN_IMAGES_DIR,
        annFile=config.TRAIN_ANN_FILE,
        vocab=vocab,
        transform=transform
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        collate_fn=lambda batch: collate_fn(batch, pad_idx=vocab.word2idx[vocab.PAD])
    )

    # ----- Models -----
    encoder = EncoderCNN(config.EMBED_SIZE).to(DEVICE)
    decoder = DecoderRNN(
        embed_size=config.EMBED_SIZE,
        hidden_size=config.HIDDEN_SIZE,
        vocab_size=len(vocab),
        num_layers=config.NUM_LAYERS
    ).to(DEVICE)

    # Trainable params: decoder + encoder projection/bn
    params = list(decoder.parameters()) + list(encoder.linear.parameters()) + list(encoder.bn.parameters())
    optimizer = optim.Adam(params, lr=config.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.word2idx[vocab.PAD])

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # ----- Training -----
    for epoch in range(config.EPOCHS):
        encoder.train()
        decoder.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}")
        for images, captions, _lengths in pbar:
            images, captions = images.to(DEVICE), captions.to(DEVICE)

            features = encoder(images)               # (B,E)
            outputs  = decoder(features, captions)   # (B,T,V)

            # Align predictions with targets: skip SOS
            logits  = outputs[:, 1:, :].contiguous() # (B,T-1,V)
            targets = captions[:, 1:].contiguous()   # (B,T-1)

            loss = criterion(logits.view(-1, logits.size(-1)),
                             targets.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")

        if config.SAVE_EVERY_EPOCH:
            ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"epoch{epoch+1}.pth")
            torch.save({
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "vocab_word2idx": vocab.word2idx,
                "vocab_idx2word": vocab.idx2word,
                "config": {k:getattr(config,k) for k in dir(config) if k.isupper()}
            }, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

if __name__ == "__main__":
    main()