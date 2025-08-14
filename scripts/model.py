import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    def __init__(self, encoded_dim=512, fine_tune=False):
        super().__init__()
        vgg = models.vgg19(pretrained=True)
        # take convolutional features (last features before classifier)
        self.features = vgg.features
        self.pool = nn.AdaptiveAvgPool2d((7,7))
        self.conv_proj = nn.Conv2d(512, encoded_dim, kernel_size=1)
        if not fine_tune:
            for p in self.features.parameters():
                p.requires_grad = False
    def forward(self, x):
        f = self.features(x)            # B x 512 x H x W
        f = self.pool(f)                # B x 512 x 7 x 7
        f = self.conv_proj(f)           # B x D x 7 x 7
        B,D,H,W = f.size()
        f = f.view(B, D, H*W)          # B x D x (H*W)
        f = f.permute(0,2,1)           # B x (H*W) x D  -> seq_len=49
        return f

class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim=256):
        super().__init__()
        self.W1 = nn.Linear(enc_dim, attn_dim)
        self.W2 = nn.Linear(dec_dim, attn_dim)
        self.V  = nn.Linear(attn_dim, 1)
    def forward(self, enc_feats, hidden): # enc_feats: B x L x D, hidden: B x dec_dim
        # score = V * tanh(W1*enc + W2*hidden)
        wh = self.W2(hidden).unsqueeze(1)     # B x 1 x attn_dim
        we = self.W1(enc_feats)               # B x L x attn_dim
        score = self.V(torch.tanh(we + wh))   # B x L x 1
        attn_weights = torch.softmax(score, dim=1) # B x L x 1
        context = (attn_weights * enc_feats).sum(dim=1) # B x D
        return context, attn_weights.squeeze(-1)

class DecoderRNN(nn.Module):
    def __init__(self, embed_dim, enc_dim, dec_dim, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attention = BahdanauAttention(enc_dim, dec_dim)
        self.rnn = nn.GRU(embed_dim + enc_dim, dec_dim, batch_first=True)
        self.fc = nn.Linear(dec_dim, vocab_size)
    def forward(self, enc_feats, captions):
        # captions: B x T (token ids)
        emb = self.embedding(captions)  # B x T x E
        B,T,E = emb.size()
        outputs = []
        h = torch.zeros(1, B, self.rnn.hidden_size).to(emb.device)
        for t in range(T):
            emb_t = emb[:,t,:]  # B x E
            context, _ = self.attention(enc_feats, h.squeeze(0)) # B x D
            rnn_in = torch.cat([emb_t, context], dim=1).unsqueeze(1) # B x 1 x (E+D)
            out, h = self.rnn(rnn_in, h)
            logits = self.fc(out.squeeze(1))
            outputs.append(logits)
        outputs = torch.stack(outputs, dim=1) # B x T x V
        return outputs
