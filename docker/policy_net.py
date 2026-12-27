"""Load the authors' network (net.py of IRCA_REPRO, 18,244 parameters) with weights saved by train_policy.py."""
import numpy as np
import torch

from net import Net


def load(path, device='cpu'):
    d = np.load(path)
    net = Net(np.zeros((3, 373, 373), np.float32), np.ones((3, 373, 373), np.float32), None, None)
    net.load_state_dict({k[2:]: torch.from_numpy(d[k]) for k in d.files if k.startswith('w.')})
    net.input_cc_mean, net.input_cc_std = d['cc_mean'], d['cc_std']
    net.input_raw_mean = d['vec_mean'], d['raw_mean'].astype(np.float32)
    net.input_raw_std = d['vec_std'], d['raw_std'].astype(np.float32)
    net._device = device
    return net.to(device).eval()


def inputs(image, garden):
    """The three inputs as eval_policy.py builds them. image: 373 x 373 x 3."""
    types = garden.type_grid()
    raw = np.zeros((1, 13, 150, 150), np.float32)
    for t in range(11):
        raw[0, t] = types == t
    raw[0, 11], raw[0, 12] = garden.water, garden.health
    x = torch.from_numpy(np.ascontiguousarray(image).transpose(2, 0, 1)[None].astype(np.float32))
    return x, torch.from_numpy(raw), torch.from_numpy(garden.cover_with_soil()[None].astype(np.float32))
