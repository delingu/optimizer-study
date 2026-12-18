import torch

def newton_schulz(g, steps=5):
    a, b, c = 3.4445, -4.775, 2.0315
    x = g.bfloat16()
    tall = g.size(0) > g.size(1)
    if tall:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        A = x @ x.T
        B = b * A + c * A @ A
        x = a * x + B @ x
    if tall:
        x = x.T
    return x

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0.05, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if 'buf' not in state:
                    state['buf'] = torch.zeros_like(p)
                state['buf'].lerp_(p.grad, 1 - group['momentum'])
                update = p.grad.lerp(state['buf'], group['momentum'])
                update = newton_schulz(update, group['ns_steps'])
                update = update * max(1, p.size(0) / p.size(1)) ** 0.5
                p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(update.to(p.dtype), alpha=-group['lr'])

def split_muon(model):
    muon = [p for n, p in model.named_parameters() if n.startswith('blocks.') and p.ndim == 2]
    ids = [id(p) for p in muon]
    aux = [p for p in model.parameters() if id(p) not in ids]
    return muon, aux

def groups(params, wd):
    return [
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': wd},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0},
    ]

def build(name, model, lr=None, wd=None):
    params = list(model.parameters())
    if name == 'sgd':
        lr = 0.1 if lr is None else lr
        wd = 1e-4 if wd is None else wd
        opts = [torch.optim.SGD(groups(params, wd), lr=lr, momentum=0.9, nesterov=True)]
    elif name == 'adam':
        lr = 3e-4 if lr is None else lr
        wd = 1e-4 if wd is None else wd
        opts = [torch.optim.Adam(groups(params, wd), lr=lr, betas=(0.9, 0.999), eps=1e-8)]
    elif name == 'adamw':
        lr = 3e-4 if lr is None else lr
        wd = 0.05 if wd is None else wd
        opts = [torch.optim.AdamW(groups(params, wd), lr=lr, betas=(0.9, 0.999), eps=1e-8)]
    elif name == 'muon':
        lr = 0.02 if lr is None else lr
        wd = 0.05 if wd is None else wd
        muon, aux = split_muon(model)
        opts = [
            Muon(muon, lr=lr, weight_decay=wd),
            torch.optim.AdamW(groups(aux, wd), lr=3e-4, betas=(0.9, 0.999), eps=1e-8),
        ]
    for o in opts:
        for g in o.param_groups:
            g['base_lr'] = g['lr']
    return opts

def lr_scale(step, total, warmup, min_ratio=0.01):
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + torch.cos(torch.tensor(t * 3.141592653589793)).item())
