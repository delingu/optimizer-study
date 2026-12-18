import argparse
import hashlib
import json
import os
import platform
import time
import torch
import torch.nn.functional as F
from model import SmallViT
from preprocessing import preprocess
from data import load_split
from optim import build, lr_scale

p = argparse.ArgumentParser()
p.add_argument('--opt', required=True, choices=['sgd', 'adam', 'adamw', 'muon'])
p.add_argument('--epochs', type=int, default=60)
p.add_argument('--warmup', type=int, default=5)
p.add_argument('--bs', type=int, default=128)
p.add_argument('--lr', type=float, default=None)
p.add_argument('--wd', type=float, default=None)
p.add_argument('--out', default=None)
p.add_argument('--sub', type=int, default=1)
p.add_argument('--notest', action='store_true')
a = p.parse_args()

out = a.out or f'runs/{a.opt}'
os.makedirs(out, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
use_bf16 = dev == 'cuda'

xtr, ytr = load_split('train')
xva, yva = load_split('val')
xtr, ytr, xva, yva = xtr[::a.sub].to(dev), ytr[::a.sub].to(dev), xva[::a.sub].to(dev), yva[::a.sub].to(dev)
n = len(xtr)
steps_per_epoch = (n + a.bs - 1) // a.bs
total_steps = steps_per_epoch * a.epochs
warmup_steps = steps_per_epoch * a.warmup

os.makedirs('runs', exist_ok=True)
torch.manual_seed(42)
model = SmallViT()
if os.path.exists('runs/init.pt'):
    model.load_state_dict(torch.load('runs/init.pt'))
else:
    torch.save(model.state_dict(), 'runs/init.pt')
h = hashlib.sha256()
for name, t in model.state_dict().items():
    h.update(name.encode())
    h.update(t.contiguous().numpy().tobytes())
init_hash = h.hexdigest()
model = model.to(dev)
opts = build(a.opt, model, a.lr, a.wd)

def evaluate(x, y):
    model.eval()
    loss, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), 512):
            xb = preprocess(x[i:i + 512], False, None)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb)
            loss += F.cross_entropy(logits.float(), y[i:i + 512], reduction='sum').item()
            correct += (logits.argmax(1) == y[i:i + 512]).sum().item()
    return loss / len(x), correct / len(x)

def sync():
    if dev == 'cuda':
        torch.cuda.synchronize()

log = {'epochs': [], 'steps': []}
start_epoch, elapsed, best_acc, best_epoch = 0, 0.0, -1.0, -1
if os.path.exists(f'{out}/last.pt'):
    ck = torch.load(f'{out}/last.pt')
    model.load_state_dict(ck['model'])
    for o, s in zip(opts, ck['opts']):
        o.load_state_dict(s)
    log, start_epoch, elapsed = ck['log'], ck['epoch'], ck['elapsed']
    best_acc, best_epoch = ck['best_acc'], ck['best_epoch']
    print('resumed from epoch', start_epoch)

step = start_epoch * steps_per_epoch
for epoch in range(start_epoch, a.epochs):
    model.train()
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42 + 1000 + epoch)).to(dev)
    g_aug = torch.Generator(device=dev).manual_seed(42 + 2000 + epoch)
    tot_loss, tot_correct = 0.0, 0
    sync()
    t0 = time.time()
    for i in range(0, n, a.bs):
        idx = perm[i:i + a.bs]
        xb = preprocess(xtr[idx], True, g_aug)
        yb = ytr[idx]
        scale = lr_scale(step, total_steps, warmup_steps)
        for o in opts:
            for g in o.param_groups:
                g['lr'] = g['base_lr'] * scale
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(xb)
        loss = F.cross_entropy(logits.float(), yb)
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        step += 1
        tot_loss += loss.item() * len(idx)
        tot_correct += (logits.argmax(1) == yb).sum().item()
        if step % 25 == 0:
            sync()
            log['steps'].append({'step': step, 'epoch': epoch + 1, 'time': elapsed + time.time() - t0,
                                 'loss': loss.item(), 'grad_norm': gnorm.item()})
    sync()
    epoch_time = time.time() - t0
    elapsed += epoch_time
    val_loss, val_acc = evaluate(xva, yva)
    log['epochs'].append({'epoch': epoch + 1, 'time': elapsed, 'epoch_time': epoch_time,
                          'train_loss': tot_loss / n, 'train_acc': tot_correct / n,
                          'val_loss': val_loss, 'val_acc': val_acc, 'val_err': 1 - val_acc})
    print(f"{a.opt} epoch {epoch + 1}/{a.epochs} train {tot_loss / n:.4f} val_acc {val_acc:.4f} time {elapsed:.0f}s", flush=True)
    if val_acc > best_acc:
        best_acc, best_epoch = val_acc, epoch + 1
        torch.save(model.state_dict(), f'{out}/best.pt')
    torch.save({'model': model.state_dict(), 'opts': [o.state_dict() for o in opts], 'log': log,
                'epoch': epoch + 1, 'elapsed': elapsed, 'best_acc': best_acc, 'best_epoch': best_epoch},
               f'{out}/last.pt')
    json.dump(log, open(f'{out}/log.json', 'w'))

if not os.path.exists(f'{out}/results.json'):
    if a.notest:
        test_loss, test_acc = None, None
    else:
        model.load_state_dict(torch.load(f'{out}/best.pt'))
        xte, yte = load_split('test')
        test_loss, test_acc = evaluate(xte[::a.sub].to(dev), yte[::a.sub].to(dev))
    times = sorted(e['epoch_time'] for e in log['epochs'][1:]) or [log['epochs'][0]['epoch_time']]
    res = {
        'opt': a.opt, 'lr': a.lr, 'wd': a.wd, 'epochs': a.epochs, 'best_epoch': best_epoch,
        'best_val_acc': best_acc, 'test_acc': test_acc, 'test_err': None if test_acc is None else 1 - test_acc, 'test_loss': test_loss,
        'total_train_time': elapsed, 'step_time': times[len(times) // 2] / steps_per_epoch,
        'init_hash': init_hash, 'torch': torch.__version__, 'python': platform.python_version(),
        'device': torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu',
        'bf16': use_bf16, 'tf32': torch.backends.cuda.matmul.allow_tf32,
    }
    json.dump(res, open(f'{out}/results.json', 'w'), indent=2)
    print(res)
