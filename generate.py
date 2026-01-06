import torch
from torchvision import transforms
from PIL import Image
import argparse
import config

from models.encoder import EncoderCNN
from models.decoder import DecoderRNN
from utils.vocabulary import Vocabulary

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_vocab_from_checkpoint(ckpt):
    vocab = Vocabulary()
    vocab.word2idx = ckpt["vocab_word2idx"]
    vocab.idx2word = {int(k):v for k,v in ckpt["vocab_idx2word"].items()} \
        if isinstance(next(iter(ckpt["vocab_idx2word"].keys())), str) else ckpt["vocab_idx2word"]
    return vocab

def load_image(path):
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
    ])
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0).to(DEVICE)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to image file.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained .pth checkpoint.")
    parser.add_argument("--max_len", type=int, default=20)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=DEVICE)
    vocab = load_vocab_from_checkpoint(ckpt)

    encoder = EncoderCNN(config.EMBED_SIZE).to(DEVICE)
    decoder = DecoderRNN(config.EMBED_SIZE, config.HIDDEN_SIZE, len(vocab), config.NUM_LAYERS).to(DEVICE)
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    encoder.eval(); decoder.eval()

    img_tensor = load_image(args.image)
    with torch.no_grad():
        features = encoder(img_tensor)
        words = decoder.sample(features, vocab, max_len=args.max_len)

    print("Caption:", " ".join(words))

if __name__ == "__main__":
    main()