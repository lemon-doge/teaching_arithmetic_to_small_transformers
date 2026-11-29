"""Controlled follow-up to arithmetic_cuda.py (single CUDA GPU).

A: 64/64 greedy (load existing weights, re-evaluate)
B: 64/64 temperature .8 (same weights, no retraining)
C: 256/64 greedy (retrain)
D: 64/256 greedy (retrain)
E: 256/256 temperature .8 (retrain; also evaluate greedily as E_greedy)
All conditions use the original saved train/val/test data, 2000 examples,
5000 updates, both formats, and seeds 0 and 1 by default.
"""
import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

DEVICE = 'cuda'
BF16 = False  # set in main
VOCAB = '0123456789+=$'
STOI = {c: i for i, c in enumerate(VOCAB)}
LAYERS, HEADS, WIDTH = 6, 6, 384
N, STEPS, EVAL_EVERY = 2000, 5000, 500
TEMPERATURE = .8
SAMPLE_SEEDS = [12345, 12346, 12347]
FORMATS = ('plain', 'reverse')
SETTINGS = {'C': (256, 64), 'D': (64, 256), 'E': (256, 256)}


def encode(s):
    return [STOI[c] for c in s]


def target(a, b, fmt):
    s = str(a+b)
    return s if fmt == 'plain' else s[::-1]


def read_pairs(path):
    df = pd.read_csv(path)
    pairs = df[['a', 'b']].to_numpy(dtype=np.int64)
    assert np.all((pairs >= 0) & (pairs <= 999)), path
    assert len(np.unique(pairs, axis=0)) == len(pairs), path
    return pairs


def corpus(pairs, fmt):
    # Same permutation and text packing as arithmetic_cuda.py.
    pairs = np.random.default_rng(17).permutation(pairs)
    text = ''.join(f'${a}+{b}={target(int(a),int(b),fmt)}$' for a,b in pairs)
    return torch.tensor(encode(text), device=DEVICE)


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
    def __init__(self, context):
        super().__init__()
        self.tok = nn.Embedding(len(VOCAB), WIDTH)
        self.pos = nn.Embedding(context, WIDTH)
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


@torch.inference_mode()
def evaluate(model, pairs, fmt, sample_seed=None):
    """Original exact-string metric; temperature sampling only if seed is set."""
    model.eval()
    generator = None if sample_seed is None else torch.Generator(device=DEVICE).manual_seed(sample_seed)
    groups = defaultdict(list)
    for a,b in pairs:
        a,b = int(a),int(b)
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
                    logits = model(x)[:,-1]
                    if generator is None:
                        nxt = logits.argmax(-1, keepdim=True)
                    else:
                        probs = F.softmax(logits.float()/TEMPERATURE, dim=-1)
                        nxt = torch.multinomial(probs, 1, generator=generator)
                    x = torch.cat([x,nxt], dim=1)
            for (a,b,_), tokens in zip(chunk,x[:,L:].tolist()):
                raw = ''.join(VOCAB[t] for t in tokens)
                answer,sep,_ = raw.partition('$')
                decoded = answer if fmt == 'plain' else answer[::-1]
                rows.append((a,b,a+b,raw,decoded,bool(sep) and answer==target(a,b,fmt)))
    return pd.DataFrame(rows,columns=['a','b','sum','generated','decoded','exact'])


def load_model(path, context):
    model = GPT(context).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model


def train_model(folder, train, val, fmt, seed, context, batch):
    """Same optimization as the baseline, changing only context and/or batch."""
    path = folder/'model.pt'
    if path.exists():
        print('Reusing', path, flush=True)
        return load_model(path, context)
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = GPT(context).to(DEVICE)
    stream = corpus(train,fmt)
    g = torch.Generator(device=DEVICE).manual_seed(seed+10000)
    params = list(model.parameters())
    opt = torch.optim.AdamW([
        {'params':[p for p in params if p.ndim>=2], 'weight_decay':.1},
        {'params':[p for p in params if p.ndim<2], 'weight_decay':0.}],
        lr=.001, betas=(.9,.99), fused=True)
    offsets = torch.arange(context+1,device=DEVICE)
    warmup = min(100,max(1,STEPS//10))
    history = []
    if DEVICE == 'cuda': torch.cuda.synchronize()
    t0 = time.perf_counter()
    print(f'\nTraining {folder.name}: context={context}, batch={batch}', flush=True)
    for step in range(1,STEPS+1):
        model.train()
        lr = .001*step/warmup if step<=warmup else .0001+.0009*(1+math.cos(math.pi*(step-warmup)/(STEPS-warmup)))/2
        for pg in opt.param_groups: pg['lr'] = lr
        starts = torch.randint(len(stream),(batch,),device=DEVICE,generator=g)
        z = stream[(starts[:,None]+offsets)%len(stream)]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE,dtype=torch.bfloat16,enabled=BF16):
            loss = F.cross_entropy(model(z[:,:-1]).reshape(-1,len(VOCAB)),z[:,1:].reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if step == min(50,STEPS):
            if DEVICE == 'cuda': torch.cuda.synchronize()
            sec = (time.perf_counter()-t0)/step
            print(f'{sec:.3f} sec/step; ~{sec*STEPS/60:.1f} min training',flush=True)
        if step%EVAL_EVERY==0 or step==STEPS:
            acc = evaluate(model,val,fmt).exact.mean()
            history.append(dict(step=step,loss=loss.item(),val_accuracy=acc))
            pd.DataFrame(history).to_csv(folder/'learning_curve.csv',index=False)
            print(f'{step}/{STEPS}: loss={loss.item():.4f}, greedy val={acc:.2%}',flush=True)
    # Atomic rename prevents interrupted writes from being mistaken for finished checkpoints.
    torch.save(model.state_dict(),folder/'model.tmp')
    (folder/'model.tmp').replace(path)
    return model


def score(out, condition, model, pairs, fmt, seed, context, batch, sampled=False):
    folder = out/condition/f'{N}_{fmt}_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    for ss in SAMPLE_SEEDS if sampled else [None]:
        tag = 'greedy' if ss is None else f'sample_{ss}'
        result_path = folder/f'{tag}.json'
        if result_path.exists(): continue
        df = evaluate(model,pairs,fmt,ss)
        df.to_csv(folder/f'{tag}_predictions.csv',index=False)
        result = dict(experiment=condition,format=fmt,seed=seed,
                      sampling_seed=ss,context=context,batch=batch,
                      decoding='temperature_0.8' if sampled else 'greedy',
                      accuracy=float(df.exact.mean()),steps=STEPS,
                      tokens_seen=STEPS*context*batch,test_n=len(pairs))
        tmp = result_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2)); tmp.replace(result_path)
        print(f'{condition} {fmt} seed={seed} {tag}: {result["accuracy"]:.2%}',flush=True)


def report(out):
    rows = [json.loads(p.read_text()) for p in out.glob('*/*/*.json')]
    if not rows: return
    df = pd.DataFrame(rows)
    df.to_csv(out/'results.csv',index=False)
    # First average decoding repeats within each model; they are NOT independent training seeds.
    models = df.groupby(['experiment','format','seed'],as_index=False).agg(
        accuracy=('accuracy','mean'),decoding_repeats=('accuracy','size'))
    # Exclude incomplete sampled models and unmatched format pairs.
    models = models[(~models.experiment.isin(['B','E'])) | (models.decoding_repeats==len(SAMPLE_SEEDS))]
    paired = models.pivot(index=['experiment','seed'],columns='format',values='accuracy').reindex(columns=FORMATS).dropna()
    if paired.empty: return
    paired = 100*paired
    paired['reverse_gain_pp'] = paired.reverse-paired.plain
    paired.to_csv(out/'paired_accuracy_pct.csv')
    summary = paired.groupby(level='experiment').agg(['mean','std','count'])
    summary.to_csv(out/'summary_pct.csv')
    # Matched changes relative to re-evaluated A, only when both conditions exist for the seed.
    changes = []
    for comparison, reference in [('B','A'),('C','A'),('D','A'),('E','A'),('E_greedy','A'),('E','E_greedy')]:
        exps = paired.index.get_level_values('experiment')
        if comparison not in exps or reference not in exps: continue
        delta = paired.loc[comparison,list(FORMATS)].sub(paired.loc[reference,list(FORMATS)]).dropna()
        for seed,row in delta.iterrows():
            for fmt in FORMATS: changes.append(dict(comparison=f'{comparison}-{reference}',seed=seed,format=fmt,delta_pp=row[fmt]))
    pd.DataFrame(changes,columns=['comparison','seed','format','delta_pp']).to_csv(out/'changes_vs_baseline.csv',index=False)
    order = [k for k in ['A','B','C','D','E_greedy','E'] if k in summary.index]
    fig,ax = plt.subplots(figsize=(9,5))
    x = np.arange(len(order))
    for i,fmt in enumerate(FORMATS):
        q = summary.loc[order,fmt]
        ax.bar(x+(i-.5)*.36,q['mean'],.36,yerr=q['std'].fillna(0),capsize=3,label=fmt)
    ax.set_xticks(x,order); ax.set(ylabel='Test exact-match accuracy (%)',ylim=(0,120),title='2,000 training examples; mean ± SD across matched training seeds')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'ablations.png',dpi=180); plt.close(fig)
    print('\nMatched results (%):\n',paired.round(3),flush=True)


def main():
    global BF16
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline',type=Path,default=Path('cuda_results'))
    parser.add_argument('--out',type=Path,default=Path('cuda_ablations'))
    parser.add_argument('--experiments',nargs='+',choices=['A','B','C','D','E'],default=['A','B','C','D','E'])
    parser.add_argument('--seeds',nargs='+',type=int,choices=[0,1],default=[0,1])
    args = parser.parse_args()
    assert torch.cuda.is_available(), 'CUDA GPU required'
    torch.set_float32_matmul_precision('high')
    BF16 = torch.cuda.is_bf16_supported()
    base,out = args.baseline,args.out
    config = json.loads((base/'config.json').read_text())
    expected = dict(steps=STEPS,batch=64,context=64,layers=LAYERS,heads=HEADS,width=WIDTH,val_n=512,test_n=10000,eval_every=EVAL_EVERY,data_seed=2026)
    for k,v in expected.items():
        if config.get(k)!=v: raise ValueError(f'Baseline {k}={config.get(k)}; expected {v}. Use the original run.')
    if config.get('bf16')!=BF16 or config.get('torch')!=torch.__version__:
        print('WARNING: baseline precision or PyTorch version differs; record this when comparing.',flush=True)
    paths = [base/f'train_{N}.csv',base/'val.csv',base/'test.csv']
    train,val,test = map(read_pairs,paths)
    assert (len(train),len(val),len(test))==(N,512,10000)
    unordered = lambda p: set(map(tuple,np.sort(p,axis=1)))
    assert not unordered(train)&unordered(val) and not unordered(train)&unordered(test), 'Train/holdout leakage'
    assert not set(map(tuple,val))&set(map(tuple,test)), 'Validation/test overlap'
    # Provenance and safe resumption: reject changed input files or configuration.
    out.mkdir(parents=True,exist_ok=True)
    metadata = dict(baseline_config=config,data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                    torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),bf16=BF16,
                    sampling_seeds=SAMPLE_SEEDS,temperature=TEMPERATURE,settings=SETTINGS,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    metadata = json.loads(json.dumps(metadata))
    mp = out/'config.json'
    if mp.exists() and json.loads(mp.read_text())!=metadata:
        raise ValueError('Inputs/config changed; choose a fresh --out directory.')
    mp.write_text(json.dumps(metadata,indent=2))
    print(f'GPU: {torch.cuda.get_device_name()} | BF16={BF16}',flush=True)
    # Always re-evaluate A alongside B to compare decoding on exactly the same weights.
    for exp in ['A','B','C','D','E']:
        if exp not in args.experiments and not (exp=='A' and 'B' in args.experiments): continue
        for seed in args.seeds:
            for fmt in FORMATS if seed%2==0 else FORMATS[::-1]:
                if exp in ('A','B'):
                    context,batch = 64,64
                    model = load_model(base/f'{N}_{fmt}_{seed}'/'model.pt',context)
                else:
                    context,batch = SETTINGS[exp]
                    model = train_model(out/exp/f'{N}_{fmt}_{seed}',train,val,fmt,seed,context,batch)
                score(out,exp,model,test,fmt,seed,context,batch,sampled=exp in ('B','E'))
                if exp=='E':
                    score(out,'E_greedy',model,test,fmt,seed,context,batch)
                del model
                report(out)
    print('Finished. Results:',out.resolve(),flush=True)


if __name__ == '__main__':
    main()
