"""Small convolutional network that learns a deviation from an offset."""
import numpy as np
import torch
import torch.nn as nn

from common import DATA, NODATA


def load_patches(basin, scaling=None):
    """15 x 15 patches at 90 m around every location, and the scaling used."""
    d = np.load(DATA / "processed" / f"{basin.name}_grids90.npz")
    inside, out, used = d["inside"], [], []
    for i, a in enumerate(d["grids"].astype(np.float32)):
        if scaling is None:
            lo, hi = np.percentile(a[inside], [.5, 99.5])
            a = np.clip(a, lo, hi)
            mu, sd = a[inside].mean(), a[inside].std()
        else:
            lo, hi, mu, sd = scaling[i]
            a = np.clip(a, lo, hi)
        used.append((lo, hi, mu, sd))
        out.append((a - mu) / sd)
    g = np.pad(np.stack(out), ((0, 0), (7, 7), (7, 7)), mode="reflect")
    r3 = np.minimum(basin.row // 3, inside.shape[0] - 1)
    c3 = np.minimum(basin.col // 3, inside.shape[1] - 1)
    patches = torch.empty((basin.n, 9, 15, 15))
    for i, (r, c) in enumerate(zip(r3, c3)):
        patches[i] = torch.from_numpy(g[:, r:r + 15, c:c + 15])
    return patches, used


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(9, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(73, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        return self.head(torch.cat([self.conv(x).amax((2, 3)), x[:, :, 7, 7]], 1))[:, 0]


def train(basin, patches, mask, events, offset, penalty, seed, min_steps=250):
    torch.manual_seed(seed)
    net = Net()
    Y = torch.tensor(np.where(basin.Y == NODATA, 0, basin.Y), dtype=torch.float32)
    known = torch.tensor(basin.Y < NODATA)
    g = torch.tensor(basin.g, dtype=torch.float32)
    rows = torch.tensor(np.where(mask & (basin.Y[:, events] < NODATA).any(1))[0])
    off = torch.tensor(offset, dtype=torch.float32)
    steps = max(min_steps, 8 * len(rows) // 512)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    for _ in range(steps):
        i = rows[torch.randint(len(rows), (512,))]
        f = net(patches[i])
        z = (off[i] + f)[:, None].expand(-1, len(events))
        k = known[i][:, events]
        loss = nn.functional.binary_cross_entropy_with_logits(z[k], Y[i][:, events][k])
        loss = loss + penalty * (g[i] * f * f).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


def predict(net, patches, rows, offset):
    with torch.no_grad():
        f = [net(patches[k]).numpy() for k in torch.tensor(rows).split(4096)]
    return offset[rows] + np.concatenate(f)
