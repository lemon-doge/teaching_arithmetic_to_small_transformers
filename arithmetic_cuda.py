# %% [markdown]
# # Teaching Arithmetic to Small Transformers (ICLR 2024)
# Reduced-compute reproduction of Figure 8 (left): plain vs reversed output.
# Both formats use $ delimiters, the same training pairs and initialization.
# https://openreview.net/forum?id=dsUB4bst9S
# https://github.com/lee-ny/teaching_arithmetic
# CUDA only. Install torch (CUDA build), numpy, pandas, matplotlib.
# %%
import math
import time
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

# Change only these settings to adjust the experiment budget.
SIZES = [3000, 2000, 5000]  # most informative comparison first
SEEDS = [0, 1]             # use [0] for a faster six-run sweep
STEPS = 5000
BATCH = 64
CONTEXT = 64
LAYERS, HEADS, WIDTH = 6, 6, 384
VAL_N, TEST_N = 512, 10000
EVAL_EVERY = 500
OUT = Path('cuda_results')
OUT.mkdir(exist_ok=True)

assert torch.cuda.is_available(), 'CUDA-enabled PyTorch and an NVIDIA GPU are required.'
DEVICE = 'cuda'
BF16 = torch.cuda.is_bf16_supported()
torch.set_float32_matmul_precision('high')
config = dict(steps=STEPS, batch=BATCH,
              context=CONTEXT, layers=LAYERS, heads=HEADS, width=WIDTH,
              val_n=VAL_N, test_n=TEST_N, eval_every=EVAL_EVERY,
              data_seed=2026, gpu=torch.cuda.get_device_name(),
              torch=torch.__version__, cuda=torch.version.cuda, bf16=BF16)
# Avoid accidentally mixing different experiments in one output directory.
config_path = OUT / 'config.json'
if config_path.exists():
    assert json.loads(config_path.read_text()) == config, 'Use a new OUT directory for a changed configuration.'
config_path.write_text(json.dumps(config, indent=2))
print(config, flush=True)

# %% [markdown]
# ## 1. Balanced synthetic data
# All 100 single-digit pairs, 9% two-digit pairs, remaining three-digit
# pairs balanced across 0,1,2,3 carries. Smaller training sets are nested.
# Holdout excludes both training pairs and their swapped versions, including
# all pairs in the 10k master pool. This is stricter than the paper.
# %%
def carry_count(a, b):
    a, b = np.asarray(a).copy(), np.asarray(b).copy()
    carry = np.zeros_like(a)
    count = np.zeros_like(a)
    for _ in range(3):
        carry = (a % 10 + b % 10 + carry >= 10).astype(int)
        count += carry
        a //= 10
        b //= 10
    return count

rng = np.random.default_rng(2026)
ids = np.arange(1_000_000)
a, b = ids // 1000, ids % 1000
length = np.where(np.maximum(a, b) < 10, 1,
                  np.where(np.maximum(a, b) < 100, 2, 3))
carries = carry_count(a, b)
pool1 = ids[length == 1]
pool2 = rng.permutation(ids[length == 2])
pool3 = [rng.permutation(ids[(length == 3) & (carries == k)]) for k in range(4)]

def train_ids(n):
    assert 500 <= n <= 10000
    n2 = round(.09 * n)
    n3 = n - 100 - n2
    return np.concatenate([pool1, pool2[:n2]] +
                          [p[:n3//4 + (i < n3%4)] for i,p in enumerate(pool3)])

train = {n: train_ids(n) for n in SIZES}
master = train_ids(10000)
blocked = np.zeros(len(ids), dtype=bool)
blocked[master] = True
blocked[(master % 1000)*1000 + master//1000] = True
holdout = rng.choice(ids[~blocked], 12000, replace=False)
val, test = holdout[:VAL_N], holdout[2000:2000+TEST_N]
assert VAL_N <= 2000 and TEST_N <= 10000
for n, pairs in train.items():
    assert len(np.unique(pairs)) == n and not blocked[holdout].any()
    assert not np.intersect1d(pairs, holdout).size
    pd.DataFrame({'a': pairs//1000, 'b': pairs%1000}).to_csv(OUT/f'train_{n}.csv', index=False)
for name, pairs in [('val', val), ('test', test)]:
    pd.DataFrame({'a': pairs//1000, 'b': pairs%1000}).to_csv(OUT/f'{name}.csv', index=False)

# %% [markdown]
# ## 2. Character-level causal Transformer
# $587+648=1235$ versus $587+648=5321$. Identical token counts.
# Learn all next tokens in randomly sampled packed text windows.
# Paper dimensions (6/6/384), reduced batch/context (64/64 vs 256/256).
# %%
VOCAB = '0123456789+=$'
STOI = {c:i for i,c in enumerate(VOCAB)}

def encode(s):
    return [STOI[c] for c in s]

def target(a, b, fmt):
    s = str(a+b)
    return s if fmt == 'plain' else s[::-1]

def corpus(n, fmt):
    pairs = np.random.default_rng(17).permutation(train[n])
    text = ''.join(f'${a}+{b}={target(a,b,fmt)}$' for a,b in
                   [(int(k//1000), int(k%1000)) for k in pairs])
    return torch.tensor(encode(text), device=DEVICE)

assert target(587,648,'reverse') == '5321'

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3*WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.ln2 = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 4*WIDTH), nn.GELU(approximate='tanh'),
                                 nn.Linear(4*WIDTH, WIDTH), nn.Dropout(.2))
        self.drop = nn.Dropout(.2)

    def forward(self, x):
        B,T,D = x.shape
        q,k,v = self.qkv(self.ln1(x)).reshape(B,T,3,HEADS,D//HEADS).permute(2,0,3,1,4).unbind(0)
        y = F.scaled_dot_product_attention(q,k,v, is_causal=True,
                                           dropout_p=.2 if self.training else 0.)
        x = x + self.drop(self.proj(y.transpose(1,2).reshape(B,T,D)))
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(len(VOCAB), WIDTH)
        self.pos = nn.Embedding(CONTEXT, WIDTH)
        self.drop = nn.Dropout(.2)
        self.blocks = nn.Sequential(*(Block() for _ in range(LAYERS)))
        self.ln = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, len(VOCAB), bias=False)
        self.head.weight = self.tok.weight
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
        for name,p in self.named_parameters():
            if name.endswith(('proj.weight', 'mlp.2.weight')):
                nn.init.normal_(p, std=.02/math.sqrt(2*LAYERS))

    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device)
        return self.head(self.ln(self.blocks(self.drop(self.tok(x)+self.pos(pos)))))

# %% [markdown]
# ## 3. Evaluation: greedy autoregressive generation, no teacher forcing
# Exact answer string + terminating delimiter required. At most 4 digits.
# The paper uses temperature .8 decoding; greedy is our explicit deviation.
# %%
@torch.no_grad()
def evaluate(model, pairs, fmt):
    model.eval()
    groups = defaultdict(list)
    for k in pairs:
        a,b = int(k//1000), int(k%1000)
        prompt = f'${a}+{b}='
        groups[len(prompt)].append((a,b,prompt))
    rows = []
    for group in groups.values():
        for start in range(0,len(group),256):
            chunk = group[start:start+256]
            x = torch.tensor([encode(p) for _,_,p in chunk], device=DEVICE)
            L = x.size(1)
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=BF16):
                for _ in range(5):
                    x = torch.cat([x, model(x)[:,-1].argmax(-1, keepdim=True)], dim=1)
            for (a,b,_), tokens in zip(chunk, x[:,L:].tolist()):
                raw = ''.join(VOCAB[t] for t in tokens)
                answer, sep, _ = raw.partition('$')
                decoded = answer if fmt == 'plain' else answer[::-1]
                rows.append((a,b,a+b,raw,decoded,bool(sep) and answer==target(a,b,fmt)))
    df = pd.DataFrame(rows, columns=['a','b','sum','generated','decoded','exact'])
    df['carries'] = carry_count(df.a.to_numpy(), df.b.to_numpy())
    return df

# %% [markdown]
# ## 4. Train one model from scratch
# Matched initial weights and batch offsets for the two formats.
# AdamW, BF16 if supported (otherwise FP32/TF32), 100-step warmup, cosine decay.
# Save validation history during training, final model and predictions at completion.
# %%
def run(n, fmt, seed):
    folder = OUT / f'{n}_{fmt}_{seed}'
    folder.mkdir(exist_ok=True)
    done = folder / 'result.json'
    if done.exists():
        print('Already complete:', folder.name, flush=True)
        return
    torch.manual_seed(seed)
    model = GPT().to(DEVICE)
    stream = corpus(n, fmt)
    g = torch.Generator(device=DEVICE).manual_seed(seed+10000)
    params = list(model.parameters())
    opt = torch.optim.AdamW([
        {'params':[p for p in params if p.ndim>=2], 'weight_decay':.1},
        {'params':[p for p in params if p.ndim<2], 'weight_decay':0.}],
        lr=.001, betas=(.9,.99), fused=True)
    offsets = torch.arange(CONTEXT+1, device=DEVICE)
    history = []
    warmup = min(100, max(1,STEPS//10))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    print(folder.name, f'{sum(p.numel() for p in params):,} parameters', flush=True)
    for step in range(1, STEPS+1):
        model.train()
        lr = .001*step/warmup if step<=warmup else .0001+.0009*(1+math.cos(math.pi*(step-warmup)/(STEPS-warmup)))/2
        for pg in opt.param_groups:
            pg['lr'] = lr
        starts = torch.randint(len(stream), (BATCH,), device=DEVICE, generator=g)
        z = stream[(starts[:,None]+offsets) % len(stream)]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=BF16):
            loss = F.cross_entropy(model(z[:,:-1]).reshape(-1,len(VOCAB)), z[:,1:].reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if step == min(50,STEPS):
            torch.cuda.synchronize()
            seconds = (time.perf_counter()-t0)/step
            print(f'{seconds:.3f} sec/step; ~{seconds*STEPS/60:.1f} min/run (training only)', flush=True)
        if step % EVAL_EVERY == 0 or step == STEPS:
            acc = evaluate(model, val, fmt).exact.mean()
            history.append(dict(step=step, loss=loss.item(), val_accuracy=acc))
            pd.DataFrame(history).to_csv(folder/'learning_curve.csv', index=False)
            print(f'{step}/{STEPS}: loss={loss.item():.4f}, val={acc:.2%}', flush=True)
    predictions = evaluate(model, test, fmt)
    predictions.to_csv(folder/'predictions.csv', index=False)
    torch.save(model.state_dict(), folder/'model.pt')
    result = dict(N=n, format=fmt, seed=seed, accuracy=float(predictions.exact.mean()),
                  steps=STEPS, tokens_seen=STEPS*BATCH*CONTEXT,
                  seconds=time.perf_counter()-t0)
    result.update({f'carry_{k}':float(v) for k,v in predictions.groupby('carries').exact.mean().items()})
    done.write_text(json.dumps(result, indent=2))
    print('TEST:', folder.name, f'{result["accuracy"]:.2%}', flush=True)

# %% [markdown]
# ## 5. Report results from complete matched pairs only
# Paper points below are approximate visual readings from Fig. 8, not raw data.
# Plots are updated after every pair, so stopping early still leaves usable data.
# %%
def report():
    results = [json.loads(p.read_text()) for p in OUT.glob('*/result.json')]
    if not results:
        return
    df = pd.DataFrame(results)
    df.to_csv(OUT/'results.csv', index=False)
    paired = df.pivot(index=['N','seed'], columns='format', values='accuracy').reindex(columns=['plain','reverse']).dropna()
    if paired.empty:
        return
    paired['delta_pp'] = 100*(paired.reverse-paired.plain)
    paired.to_csv(OUT/'paired_differences.csv')
    print(paired, flush=True)
    mean = paired.groupby(level='N')[['plain','reverse']].mean()*100
    sd = paired.groupby(level='N')[['plain','reverse']].std()*100
    mean.to_csv(OUT/'mean_accuracy_pct.csv')
    sd.to_csv(OUT/'sd_accuracy_pct.csv')
    fig,ax = plt.subplots(figsize=(7,4.5))
    for fmt, color, ref in [('plain','C0',[8,44,79,80,97]), ('reverse','C1',[26,87,93,100,100])]:
        ax.errorbar(mean.index,mean[fmt],yerr=sd[fmt].fillna(0),fmt='o-',color=color,
                    capsize=3,label=f'Ours {fmt}')
        ax.plot([2000,3000,4000,5000,10000],ref,'--',color=color,alpha=.5,label=f'Paper {fmt} (approx.)')
    ax.set(xlabel='Unique training examples', ylabel='Exact accuracy (%)', ylim=(-3,103))
    ax.legend(); fig.tight_layout(); fig.savefig(OUT/'accuracy.png',dpi=180); plt.close(fig)
    fig,ax = plt.subplots(figsize=(7,4.5))
    for p in sorted(OUT.glob('*/learning_curve.csv')):
        q = pd.read_csv(p)
        ax.plot(q.step,100*q.val_accuracy,label=p.parent.name)
    ax.set(xlabel='Optimizer steps',ylabel='Validation exact accuracy (%)',ylim=(-3,103))
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT/'learning_curves.png',dpi=180); plt.close(fig)

# %%
for seed in SEEDS:
    for n in SIZES:
        for fmt in ('plain','reverse') if seed%2==0 else ('reverse','plain'):
            run(n, fmt, seed)
        report()

# %% [markdown]
# Report the gap in percentage points, mean and SD across matched seeds.
# One seed gives no estimate of between-seed variability. A single pair is
# an ablation, not evidence for a phase transition. The setup differs from
# the paper in token budget (16x fewer tokens/update), split and decoding.
# The matrix recovery investigation is separate from this neural experiment.
