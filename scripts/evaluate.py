import torch, os
from PIL import Image
from torchvision import transforms
from scripts.utils import load_captions, Vocab
from scripts.model import EncoderCNN, DecoderRNN

def load_vocab(path='models/checkpoint.pt'):
    d = torch.load(path, map_location='cpu')
    return d.get('vocab', {})

def generate(args):
    vocab_map = load_vocab()
    inv = {v:k for k,v in vocab_map.items()}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    enc = EncoderCNN(encoded_dim=256).to(device)
    dec = DecoderRNN(embed_dim=128, enc_dim=256, dec_dim=256, vocab_size=len(vocab_map)).to(device)
    ck = torch.load('models/checkpoint.pt', map_location=device)
    enc.load_state_dict(ck['enc']); dec.load_state_dict(ck['dec'])
    transform = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
    for img in os.listdir(args.img_dir):
        if not img.lower().endswith('.jpg'): continue
        im = Image.open(os.path.join(args.img_dir, img)).convert('RGB')
        x = transform(im).unsqueeze(0).to(device)
        feats = enc(x)
        # greedy decode using <sos> token start (1) and assume max_len 15
        idx2word = inv
        sos = 1; eos = 2; pad = 0
        seq = [sos]
        h = torch.zeros(1,1,dec.rnn.hidden_size).to(device)
        for t in range(14):
            emb = dec.embedding(torch.tensor([seq[-1]]).to(device)).unsqueeze(0) # 1x1xE
            context, _ = dec.attention(feats, h.squeeze(0))
            rnn_in = torch.cat([emb.squeeze(1), context], dim=1).unsqueeze(1)
            out, h = dec.rnn(rnn_in, h)
            logits = dec.fc(out.squeeze(1))
            nxt = logits.argmax(-1).item()
            seq.append(nxt)
            if nxt==eos: break
        words = []
        for i in seq[1:]:
            if i==eos: break
            w = idx2word.get(i, '<unk>')
            if w in ['<pad>','<sos>','<eos>','<unk>']: continue
            words.append(w)
        print(f"{img}: {' '.join(words)}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_dir', default='data/sample_images')
    args = parser.parse_args()
    generate(args)
