import json
import os
import numpy as np
import torch
from PIL import Image

root = 'data/tiny-imagenet-200'

def load_split(name):
    rows = [json.loads(l) for l in open(f'splits/{name}.jsonl')]
    y = torch.tensor([r['label'] for r in rows])
    cache = f'data/{name}.npy'
    if os.path.exists(cache):
        x = np.load(cache)
    else:
        x = np.stack([np.array(Image.open(f"{root}/{r['path']}").convert('RGB')).transpose(2, 0, 1) for r in rows])
        np.save(cache, x)
    return torch.from_numpy(x), y
