"""
mini_gpt.py  a tiny, pedagogical GPT-style language model implementation in PyTorch


Character-level tokenizer 
Causal decoder-only Transformer (positional + token embeddings, MHA, MLP)
AdamW training loop with gradient clipping
Text sampling (temperature + top-k)

Quick start
1) Put some training text in `input.txt` (or use the default sample text)
2) Train:          python mini_gpt.py --steps 10000 --device cpu --block_size 64 --batch_size 64
3) Generate text:  python mini_gpt.py --generate --start "Once upon a " --tokens 600 --temperature 0.7 --top_k 40  


TODOs:
- switch to sub-word tokenization (BPE)
- add top-p sampling



"""
from __future__ import annotations
import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Tokenizer (character-level)
# Todo: switch to sub-word tokenization for better performance
class CharTokenizer:
    def __init__(self, text: str):
        # Build vocabulary from unique characters
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(self.stoi) # number of unique characters

    def encode(self, s: str) -> List[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids: List[int]) -> str:
        return ''.join(self.itos[i] for i in ids)


# Data utility functions

def get_default_corpus() -> str:
    return (
        "To be, or not to be, that is the question:\n"
        "Whether 'tis nobler in the mind to suffer\n"
        "The slings and arrows of outrageous fortune,\n"
        "Or to take arms against a sea of troubles\n"
    )

@dataclass
class TrainConfig:
    block_size: int = 128  # defines the maximum number of tokens (characters, here) that the model can look at at once - the context window. Kind of like how many words the model can remember at a time.
    batch_size: int = 32 
    n_layer: int = 2
    n_head: int = 2 # number of attention heads in each attention layer
    n_embd: int = 128 # the dimensionality of the embeddings and hidden states in the model
    dropout: float = 0.1
    lr: float = 3e-4 # learning rate for the optimizer
    weight_decay: float = 0.01 # weight decay (L2 regularization) to prevent overfitting
    steps: int = 500
    eval_interval: int = 100 # how often (in training steps) to evaluate the model on the validation set
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed: int = 1337

# Model components
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float, block_size: int):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"  
         # each head will have dimension head_dim = n_embd // n_head
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size # maximum context length

        # Query, Key, Value projections for all heads
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        # Output projection
        self.proj = nn.Linear(n_embd, n_embd)
        # Dropouts. Dropout is a regularization technique to prevent overfitting. It randomly sets a fraction of input units to zero during training.
        self.attn_drop = nn.Dropout(dropout) # dropout for attention weights
        self.resid_drop = nn.Dropout(dropout) # dropout for output of attention layer

        # Causal mask (lower triangular)
        # We only attend to previous tokens (including current token)
        # tril() creates a lower triangular matrix of ones. Thus, token i can only attend to tokens <= i
        # view() reshapes it to (1, 1, block_size, block_size) for broadcasting in attention computation (need leading dims for batch and heads)
        mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)

        # register_buffer ensures mask is not a model parameter but gets moved to the right device with the model
        self.register_buffer('mask', mask)

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dim
        # The sequence length is the number of tokens in the input sequence
        # The embedding dim is the size of the vector representation for each token
        # The batch size is the number of sequences processed in parallel
        qkv = self.qkv(x)  # (B, T, 3*C) 
        q, k, v = qkv.chunk(3, dim=-1)

        # reshape for multi-head: (B, n_head, T, head_dim)
        def split_heads(t):
            return t.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        # Scaled dot-product attention
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, n_head, T, T)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v  # (B, n_head, T, head_dim)

        # Merge heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.proj(y))
        return y

class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float):
        """
        A simple feed-forward neural network (MLP) with one hidden layer.
        The hidden layer has 4 times the dimension of the input/output layers (which are both linear layers of size n_embd). For the activation function, we use GELU (Gaussian Error Linear Unit), which is commonly used in Transformer architectures (it is smoother than ReLU and has been shown to perform better in practice).
        
        n_embd: input and output embedding dimension
        dropout: dropout rate for regularization
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float, block_size: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        # Transformer stack. ModuleList is used to hold a list of modules (here, Transformer blocks). Each block is an instance of the Block class defined above and contains self-attention and MLP layers. 
        self.blocks = nn.ModuleList([
            Block(cfg.n_embd, cfg.n_head, cfg.dropout, cfg.block_size)
            for _ in range(cfg.n_layer)
        ])


        # final normalization layer
        # makes the hidden activations stable and well-scaled right before converting them to logits
        # improves convergence and often lowers perplexity
        self.ln_f = nn.LayerNorm(cfg.n_embd)

        # language modeling head: the final linear layer that turns each hidden vector into logits over vocab
        self.lm_head = nn.Linear(cfg.n_embd, vocab_size, bias=False)

        # Weight tying. This means the same weights are used for both the token embeddings and the output logits layer. It reduces the number of parameters and can improve performance.
        self.lm_head.weight = self.token_emb.weight

        # Initialize weights for all modules using _init_weights below
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias) # initialize biases to zero if they exist
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """
        This method defines the forward pass of the MiniGPT model.
        It takes in a batch of token indices and optionally target token indices for computing the loss.
        idx: (B, T) tensor of token indices
        targets: (B, T) tensor of target token indices for computing loss
        """
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"Sequence length {T} > block_size {self.cfg.block_size}")
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)  # (1, T). unsqueeze needed to add batch dimension

        # pos_emb expects a tensor of position indices and returns a tensor of shape (1, T, n_embd) — a batch of position embeddings.
        x = self.token_emb(idx) + self.pos_emb(pos) # add token and positional embeddings in order to give the model information about the position of each token in the sequence
        x = self.drop(x)

        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        # Final layer norm
        x = self.ln_f(x)
        # Language modeling head to get logits over vocabulary
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Compute loss if targets are provided
        loss = None
        if targets is not None:
            # Flatten for F.cross_entropy which expects (N, C) and (N,) shapes with N being the number of samples
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad() # disable gradient calculation for efficiency during generation
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 200, temperature: float = 1.0, top_k: int | None = None):
        """
        Generate new tokens given a starting sequence of token indices.
        idx: (B, T) tensor of starting token indices
        max_new_tokens: number of new tokens to generate
        temperature: controls randomness in sampling. Higher values increase randomness.
        top_k: if specified, only consider the top_k most probable tokens at each step
        """
        self.eval() # set model to eval mode

        # Generate tokens one by one
        for _ in range(max_new_tokens):

            # crop idx to the last block_size tokens (context window) 
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8) # scale logits by temperature

            # optionally crop to top_k logits if top_k is specified
            if top_k is not None:
                v, _ = torch.topk(logits, k=top_k) # get top_k values. topk() returns (values, indices)
                logits[logits < v[:, [-1]]] = -float('inf') # set logits not in top_k to -inf so their softmax prob is 0
            probs = F.softmax(logits, dim=-1) # convert logits to probabilities dim=-1 means softmax over vocab dimension where vocab dimension is the last dimension of logits (logits shape is (B, vocab_size))
            next_token = torch.multinomial(probs, num_samples=1) # sample next token from a categorical distribution defined by probs
            idx = torch.cat((idx, next_token), dim=1) # append sampled token to sequence
        return idx




    
# Training helpers

def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    # Random sequences of length block_size
    ix = torch.randint(0, data.size(0) - block_size - 1, (batch_size,)) # random starting indices for each sequence in the batch
    x = torch.stack([data[i:i + block_size] for i in ix]) # input sequences. stack() combines a list of tensors into a single tensor along a new dimension (here, the batch dimension)
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device) # move to device (CPU or GPU)



# Utility to view summary of ckpt file

def ckpt_summary(ckpt_path : str = 'mini_gpt.ckpt'):

    # Load the checkpoint (map to CPU to avoid GPU requirement)
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # Show the top-level keys
    print("Top-level keys:", ckpt.keys())

    # If you want to inspect the model weights:
    model_state = ckpt.get("model_state", {})
    print(f"\nModel has {len(model_state)} parameter tensors\n")

    # Show some parameter names and shapes
    for name, tensor in list(model_state.items())[:10]:  # show first 10 only
        print(f"{name:40s} {tuple(tensor.shape)}")

    # Show the training config
    cfg = ckpt.get("cfg", {})
    print("\nConfig dictionary:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")

    # Show vocab details 
    vocab = ckpt.get("vocab", {})
    print(f"\nVocab size: {len(vocab)}")
    print("First 20 vocab entries:", list(vocab.items())[:20])




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_summary', action='store_true', help='show summary of checkpoint and exit')
    parser.add_argument('--block_size', type=int, default=TrainConfig.block_size)
    parser.add_argument('--batch_size', type=int, default=TrainConfig.batch_size)
    parser.add_argument('--n_layer', type=int, default=TrainConfig.n_layer)
    parser.add_argument('--n_head', type=int, default=TrainConfig.n_head)
    parser.add_argument('--n_embd', type=int, default=TrainConfig.n_embd)
    parser.add_argument('--dropout', type=float, default=TrainConfig.dropout)
    parser.add_argument('--lr', type=float, default=TrainConfig.lr)
    parser.add_argument('--weight_decay', type=float, default=TrainConfig.weight_decay)
    parser.add_argument('--steps', type=int, default=TrainConfig.steps)
    parser.add_argument('--eval_interval', type=int, default=TrainConfig.eval_interval)
    parser.add_argument('--device', type=str, default=TrainConfig.device)
    parser.add_argument('--seed', type=int, default=TrainConfig.seed)
    parser.add_argument('--generate', action='store_true', help='skip training and only sample')
    parser.add_argument('--start', type=str, default='', help='prompt to start generation')
    parser.add_argument('--tokens', type=int, default=200, help='tokens to generate')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top_k', type=int, default=None)

    args = parser.parse_args()


    if args.ckpt_summary:
        ckpt_summary()
        # Exit program after showing summary
        sys.exit(0)

    
    torch.manual_seed(args.seed)

    # Load text
    txt_path = Path('input.txt')
    if txt_path.exists():
        text = txt_path.read_text(encoding='utf-8')
    else:
        print("[mini_gpt] No input.txt found — using a tiny built-in sample. Create input.txt to train on your own text.")
        text = get_default_corpus()

    # Tokenize
    tok = CharTokenizer(text)
    print(f"[mini_gpt] vocab_size={tok.vocab_size} unique chars")

    # Encode all text to integers
    data = torch.tensor(tok.encode(text), dtype=torch.long)

    # Split train/val (90/10)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    # Config + model
    cfg = TrainConfig(
        block_size=args.block_size,
        batch_size=args.batch_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        steps=args.steps,
        eval_interval=args.eval_interval,
        device=args.device,
        seed=args.seed,
    )

    model = MiniGPT(tok.vocab_size, cfg).to(cfg.device)
    # Optimizer. AdamW is Adam with weight decay (L2 regularization).
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def estimate_loss(iters: int = 50):
        model.eval() 
        out = {} # to store losses
        for split, d in [('train', train_data), ('val', val_data)]:
            losses = []
            for _ in range(iters):
                xb, yb = get_batch(d, cfg.block_size, cfg.batch_size, cfg.device)
                with torch.no_grad(): # only want eval loop to run without tracking gradients
                    _, loss = model(xb, yb) # calls model.forward()
                losses.append(loss.item())
            out[split] = sum(losses) / len(losses)
        model.train() # set back to train mode
        return out

    if not args.generate:
        model.train()
        for step in range(cfg.steps):
            xb, yb = get_batch(train_data, cfg.block_size, cfg.batch_size, cfg.device)
            logits, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True) # clear previous gradients
            loss.backward() # backpropagate to compute gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # gradient clipping to prevent exploding gradients
            optimizer.step() # update parameters based on gradients

            if step % cfg.eval_interval == 0 or step == cfg.steps - 1:
                losses = estimate_loss(iters=20) # estimate losses on train and val sets
                print(f"step {step:4d} | train loss {losses['train']:.3f} | val loss {losses['val']:.3f}")

        # Save checkpoint + tokenizer for later generation
        ckpt = {
            'model_state': model.state_dict(),
            'vocab': tok.itos,
            'stoi': tok.stoi,
            'cfg': cfg.__dict__,
        }
        torch.save(ckpt, 'mini_gpt.ckpt')
        print("[mini_gpt] Saved checkpoint to mini_gpt.ckpt")


    # Text generation
    # If checkpoint exists (or if we just trained), load it to ensure tokenizer matches
    if Path('mini_gpt.ckpt').exists():
        ckpt = torch.load('mini_gpt.ckpt', map_location=cfg.device)
        # Rebuild tokenizer from checkpoint
        tok = CharTokenizer(''.join(sorted(ckpt['stoi'].keys())))
        tok.stoi = ckpt['stoi']
        tok.itos = ckpt['vocab']
        tok.vocab_size = len(tok.stoi)
        # Rebuild model with saved cfg in case user changed CLI for gen
        saved_cfg = TrainConfig(**{**cfg.__dict__, **{k: ckpt['cfg'][k] for k in ckpt['cfg']}})
        model = MiniGPT(tok.vocab_size, saved_cfg).to(saved_cfg.device)
        model.load_state_dict(ckpt['model_state'])
        model.eval()

    if args.generate:
        if args.start == '':
            # If no prompt, start with a random token
            start_id = torch.randint(0, tok.vocab_size, (1, 1), device=cfg.device)
        else:
            start_ids = tok.encode(args.start)
            if not start_ids:
                print("[mini_gpt] Warning: none of the prompt characters are in the tokenizer.")
                start_ids = [0]
            start_id = torch.tensor([start_ids], dtype=torch.long, device=cfg.device)

        with torch.no_grad():
            out = model.generate(start_id, max_new_tokens=args.tokens, temperature=args.temperature, top_k=args.top_k)
        text_out = tok.decode(out[0].tolist())
        print("\n==== Generated ====")
        print(text_out)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n[mini_gpt] Interrupted.")
