"""Train the pruning network of IRCA_REPRO on the demonstrations of collect.py.

Same network, loss (MSE on the level), optimiser (Adadelta, 0.1, times 0.9 per epoch) and batch size (300) as the branch.
Days with 10 % or more are used 8 times (rotations and flips). The data stay in memory (12 GB on the GPU).
Usage: train_policy.py --data <folder> --val <folder> --out <folder> --seed 0 --epochs 55 --passes 1
--passes: passes over the data for each "epoch" of the learning rate schedule.
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
import torch

from net import Net

cv2.setNumThreads(1)
SHIFT = [(k, f) for f in (False, True) for k in range(4)]


def load(folder, device, limit=None):
    parts, sums, n = [], 0, 0
    for f in sorted(glob.glob(folder + '/g*.npz'))[:limit]:
        d = np.load(f)
        level = d['level']
        other = np.cumsum(level != 0.05) - 1
        parts.append(dict(
            level=level, day=d['day'], seed=d['seed'], cover=d['cover'].astype(np.float32),
            state=torch.from_numpy(d['state']).to(device), water=torch.from_numpy(d['water']).to(device),
            image=torch.from_numpy(d['image']).to(device),
            images8=torch.from_numpy(d['images8'].reshape(-1, 8, 93, 93, 3)),     # stays in RAM
            where8=np.where(level != 0.05, other + n, -1)))
        n += int((level != 0.05).sum())
        sums = sums + d['sums']
    out = {}
    for k in list(parts[0]):
        v = [p.pop(k) for p in parts]
        out[k] = torch.cat(v) if torch.is_tensor(v[0]) else np.concatenate(v)
        del v
    return out, sums


class Data:
    def __init__(self, folder, device, limit=None):
        self.d, self.sums = load(folder, device, limit)
        self.device = device
        level = self.d['level']
        plain = np.arange(len(level))
        rare = np.where(level != 0.05)[0]
        self.index = np.concatenate([np.stack([plain, np.zeros_like(plain)], 1)] +
                                    [np.stack([rare, np.full_like(rare, v)], 1) for v in range(1, 8)])
        self.cover = torch.from_numpy(self.d['cover']).to(device)
        self.level = torch.from_numpy(level.astype(np.float32)).to(device)
        self.where8 = torch.from_numpy(self.d['where8']).to(device)

    def batch(self, idx):
        i = torch.from_numpy(idx[:, 0]).to(self.device)
        v = torch.from_numpy(idx[:, 1]).to(self.device)
        state, water = self.d['state'][i].long(), self.d['water'][i].float()
        image = self.d['image'][i]
        turned = v > 0
        if turned.any():
            image[turned] = self.d['images8'][self.where8[i[turned]].cpu(), v[turned].cpu()].to(self.device)
            for n, (k, f) in enumerate(SHIFT):
                m = v == n
                if n and m.any():
                    s, w = torch.rot90(state[m], k, (1, 2)), torch.rot90(water[m], k, (1, 2))
                    state[m], water[m] = (s.flip(2), w.flip(2)) if f else (s, w)
        raw = torch.zeros(len(i), 13, 150, 150, device=self.device)
        raw.scatter_(1, (state // 4)[:, None], 1.0)
        raw[:, 11], raw[:, 12] = water, (state % 4).float()
        return image.permute(0, 3, 1, 2).float(), raw, self.cover[i], self.level[i]

    def moments(self):
        """moments.py: mean and standard deviation of every input value over the (augmented) data set"""
        n = len(self.index)
        s = np.zeros((2, 13, 150, 150))
        for k in range(0, n, 300):
            raw = self.batch(self.index[k:k + 300])[1].double()
            s += torch.stack([raw.sum(0), (raw * raw).sum(0)]).cpu().numpy()
        c = self.d['cover'][self.index[:, 0]].astype(np.float64)
        cc = self.sums.transpose(0, 3, 1, 2)
        return (cc[0] / n, np.sqrt((cc[1] / n - (cc[0] / n) ** 2).clip(0)), s[0] / n,
                np.sqrt((s[1] / n - (s[0] / n) ** 2).clip(0)), c.mean(0), c.std(0))


class FastNet(Net):
    """The authors' network with its constants kept on the device and an image that is already reduced."""

    def set_constants(self, device):
        def t(a):
            return torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.k = [t(self.input_cc_mean), t(self.input_cc_std + 1e-10), t(self.input_raw_mean[1]),
                  t(self.input_raw_std[1] + 1e-10), t(self.input_raw_mean[0]), t(self.input_raw_std[0] + 1e-10)]

    def forward(self, x):
        k = self.k
        f = torch.nn.functional.relu
        cc = self.cc_pool1(f(self.cc_bn1(self.cc_conv1((x[0] - k[0]) / k[1]))))
        cc = self.cc_fc(self.cc_pool2(f(self.cc_bn2(self.cc_conv2(cc)))))
        raw = self.raw_pool1(f(self.raw_bn1(self.raw_conv1((x[1] - k[2]) / k[3]))))
        raw = self.raw_fc(self.raw_pool2(f(self.raw_bn2(self.raw_conv2(raw)))))
        state = torch.cat((cc.flatten(1), raw.flatten(1), (x[2] - k[4]) / k[5]), 1)
        return self.fc(f(state))


def predict(net, data):
    net.eval()
    out = []
    idx = np.stack([np.arange(len(data.d['level'])), np.zeros(len(data.d['level']), int)], 1)
    with torch.no_grad():
        for k in range(0, len(idx), 300):
            b = data.batch(idx[k:k + 300])
            out.append(net(b[:3])[:, 0].cpu().numpy())
    return np.concatenate(out)


def score(p, level):
    rare = level > 0.05
    levels = np.array([0.05, 0.1, 0.16, 0.2, 0.3, 0.4])
    near = np.abs(p[:, None] - levels).argmin(1) > 0
    return dict(mse=float(np.mean((p - level) ** 2)), mse_constant=float(np.var(level)),
                hit=float(near[rare].mean()), false=float(near[~rare].mean()),
                corr=float(np.corrcoef(p, level)[0, 1]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--data', required=True)
    a.add_argument('--val', required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--epochs', type=int, default=55)
    a.add_argument('--passes', type=int, default=1)
    a.add_argument('--files', type=int, default=None)
    a = a.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(a.seed)
    data, val = Data(a.data, device, a.files), Data(a.val, device)
    cm, cs, rm, rs, vm, vs = data.moments()
    net = FastNet(cm.astype(np.float32), cs.astype(np.float32), (vm, rm), (vs, rs)).to(device)
    net.set_constants(device)
    count = sum(p.numel() for p in net.parameters())
    print(f'{len(data.d["level"])} demonstrations, {len(data.index)} with rotations, {count} parameters, {device}', flush=True)
    opt = torch.optim.Adadelta(net.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, 1, 0.9)
    os.makedirs(a.out, exist_ok=True)
    log, steps, t0 = [], 0, time.time()
    for epoch in range(1, a.epochs + 1):
        net.train()
        total = seen = 0.0
        for _ in range(a.passes):
            order = rng.permutation(len(data.index))
            for k in range(0, len(order), 300):
                x = data.batch(data.index[order[k:k + 300]])
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device, torch.bfloat16):      # a quarter faster; the loss stays in 32 bit
                    y = net(x[:3])[:, 0]
                loss = torch.nn.functional.mse_loss(y.float(), x[3])
                loss.backward()
                opt.step()
                total += loss.detach() * len(x[3])
                seen += len(x[3])
                steps += 1
        sched.step()
        row = dict(epoch=epoch, steps=steps, seconds=round(time.time() - t0), train=float(total) / seen,
                   **score(predict(net, val), val.d['level']))
        log.append(row)
        print(json.dumps(row), flush=True)
        json.dump(log, open(f'{a.out}/log_{a.seed}.json', 'w'))
        np.savez(f'{a.out}/tmp.npz', cc_mean=net.input_cc_mean, cc_std=net.input_cc_std, raw_mean=rm.astype(np.float32),
                 raw_std=rs.astype(np.float32), vec_mean=vm, vec_std=vs,
                 **{'w.' + k: v.cpu().numpy() for k, v in net.state_dict().items()})
        os.replace(f'{a.out}/tmp.npz', f'{a.out}/net_{a.seed}.npz')
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
