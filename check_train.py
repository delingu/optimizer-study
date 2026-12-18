import torch
import torch.nn.functional as F
from model import SmallViT
from preprocessing import preprocess
from optim import build, split_muon

torch.manual_seed(42)
model = SmallViT()
muon, aux = split_muon(model)
ids_m = {id(p) for p in muon}
ids_a = {id(p) for p in aux}
assert len(muon) == 24
assert ids_m.isdisjoint(ids_a)
assert len(ids_m) + len(ids_a) == len(list(model.parameters()))

x = torch.randint(0, 256, (8, 3, 64, 64), dtype=torch.uint8)
y = torch.randint(0, 200, (8,))
loss = F.cross_entropy(model(preprocess(x, True, torch.Generator().manual_seed(0))), y)
loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

for name in ['sgd', 'adam', 'adamw', 'muon']:
    m = SmallViT()
    before = [p.detach().clone() for p in m.parameters()]
    opts = build(name, m)
    F.cross_entropy(m(preprocess(x, True, torch.Generator().manual_seed(0))), y).backward()
    for o in opts:
        o.step()
    moved = sum(not torch.equal(b, p) for b, p in zip(before, m.parameters()))
    print(name, 'optimizers', len(opts), 'tensors updated', moved, '/', len(before))
print('checks passed')
