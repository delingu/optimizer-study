import json
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

names = sys.argv[1:] or ['sgd', 'adam', 'adamw', 'muon']
os.makedirs('figures', exist_ok=True)
logs = {n: json.load(open(f'runs/{n}/log.json')) for n in names}

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for n, l in logs.items():
    e = l['epochs']
    ax[0, 0].plot([r['epoch'] for r in e], [r['train_loss'] for r in e], label=n)
    ax[0, 1].plot([r['time'] / 60 for r in e], [r['train_loss'] for r in e], label=n)
    ax[1, 0].plot([r['epoch'] for r in e], [r['val_acc'] for r in e], label=n)
    ax[1, 1].plot([r['time'] / 60 for r in e], [r['val_acc'] for r in e], label=n)
for i, t in enumerate(['train loss', 'val accuracy']):
    ax[i, 0].set_xlabel('epoch')
    ax[i, 1].set_xlabel('training time (min)')
    ax[i, 0].set_ylabel(t)
    ax[i, 1].set_ylabel(t)
    ax[i, 0].legend()
plt.tight_layout()
plt.savefig('figures/curves.png', dpi=150)

plt.figure(figsize=(6, 4))
for n, l in logs.items():
    plt.plot([r['step'] for r in l['steps']], [r['grad_norm'] for r in l['steps']], label=n)
plt.xlabel('step')
plt.ylabel('grad norm (before clipping)')
plt.legend()
plt.tight_layout()
plt.savefig('figures/grad_norm.png', dpi=150)

for n in names:
    r = json.load(open(f'runs/{n}/results.json'))
    print(n, 'best epoch', r['best_epoch'], 'val', round(r['best_val_acc'], 4), 'test acc', round(r['test_acc'], 4),
          'time', round(r['total_train_time']), 's', 'step', round(r['step_time'], 4), 's')
