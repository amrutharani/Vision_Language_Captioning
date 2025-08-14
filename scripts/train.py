import torch, os, argparse, random, numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from scripts.utils import load_captions, Vocab
from scripts.model import EncoderCNN, DecoderRNN
from tqdm import tqdm

class ToyDataset(Dataset):
    def __init__(self, img_dir, captions, vocab, transform):
        self.img_dir = img_dir
        self.items = list(captions.items())
        self.vocab = vocab
        self.transform = transform
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        name, caps = self.items[idx]
        # choose first caption
        cap = caps[0]
        img = Image.open(os.path.join(self.img_dir, name)).convert('RGB')
        img = self.transform(img)
        cap_ids = torch.tensor(self.vocab.encode(cap), dtype=torch.long)
        return img, cap_ids

def collate_fn(batch):
    imgs, caps = zip(*batch)
    imgs = torch.stack(imgs)
    caps = torch.stack(caps)
    return imgs, caps

def train(args):
    captions = load_captions(args.captions)
    vocab = Vocab(min_freq=1)
    vocab.build(captions)
    transform = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
    dataset = ToyDataset(args.img_dir, captions, vocab, transform)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, collate_fn=collate_fn)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    enc = EncoderCNN(encoded_dim=256).to(device)
    dec = DecoderRNN(embed_dim=128, enc_dim=256, dec_dim=256, vocab_size=len(vocab.word2idx)).to(device)

    optim = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=vocab.word2idx['<pad>'])

    for epoch in range(args.epochs):
        enc.train(); dec.train()
        total = 0.0
        for imgs, caps in tqdm(loader):
            imgs = imgs.to(device)
            caps = caps.to(device)
            enc_feats = enc(imgs) # B x L x D
            outputs = dec(enc_feats, caps[:,:-1]) # teacher forcing: input captions except last token
            logits = outputs.reshape(-1, outputs.size(-1))
            target = caps[:,1:].reshape(-1)
            loss = loss_fn(logits, target)
            optim.zero_grad(); loss.backward(); optim.step()
            total += loss.item()
        print(f"Epoch {epoch+1}/{args.epochs} loss={total/len(loader):.4f}")
        # save tiny checkpoint
        os.makedirs('models', exist_ok=True)
        torch.save({'enc':enc.state_dict(), 'dec':dec.state_dict(), 'vocab':vocab.word2idx}, 'models/checkpoint.pt')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_dir', default='data/sample_images')
    parser.add_argument('--captions', default='data/captions.json')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch', type=int, default=2)
    args = parser.parse_args()
    train(args)
