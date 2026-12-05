"""Small 1D CNN baseline for looming detection (pure numpy, no torch needed).

Input: the prey's panoramic image and its frame difference, shape (2, 110).
Output: P(no threat), P(threat on the left), P(threat on the right).
Net: conv1d 8 filters x 7 px -> ReLU -> max-pool 5 -> dense 176 -> 3 (651 weights).
Trained on frames from simulated chases (seeds 10000+, never used for testing). Label "threat"
= the hunter is visible, closer than 0.8 m and approaching (the same rule as the benchmark's
threat onset); side = which half of the view it is in.

  python -m chase.cnn          # trains and writes chase/cnn_weights.npz (~1-2 min)
"""
import math
from pathlib import Path

import numpy as np

K, F, POOL = 7, 8, 5


def default_weights():
    return str(Path(__file__).with_name("cnn_weights.npz"))


class TinyCNN:
    def __init__(self, n_pix=110, rng=None):
        rng = rng or np.random.default_rng(0)
        self.n_pix = n_pix
        self.W1 = rng.normal(0, math.sqrt(2 / (2 * K)), (2 * K, F))
        self.b1 = np.zeros(F)
        d = (n_pix // POOL) * F
        self.W2 = rng.normal(0, math.sqrt(1 / d), (d, 3))
        self.b2 = np.zeros(3)

    @property
    def n_params(self):
        return sum(p.size for p in (self.W1, self.b1, self.W2, self.b2))

    def _patches(self, x):
        B, C, N = x.shape
        xp = np.pad(x, ((0, 0), (0, 0), (K // 2, K // 2)))
        idx = np.arange(N)[:, None] + np.arange(K)[None, :]
        return xp[:, :, idx].transpose(0, 2, 1, 3).reshape(B, N, C * K)   # (B,N,C*K)

    def forward(self, x):
        P = self._patches(x)
        h = P @ self.W1 + self.b1                          # (B,N,F)
        a = np.maximum(h, 0)
        B, N, _ = a.shape
        n = (N // POOL) * POOL
        g = a[:, :n].reshape(B, N // POOL, POOL, F)
        m = g.max(2)                                       # (B,N/POOL,F)
        z = m.reshape(B, -1) @ self.W2 + self.b2
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return p, (P, h, g, m)

    def predict(self, x):
        return self.forward(x)[0]

    def grads(self, x, y, w):
        p, (P, h, g, m) = self.forward(x)
        B = len(y)
        dz = p.copy()
        dz[np.arange(B), y] -= 1
        dz *= (w / w.sum())[:, None]
        loss = -np.sum(w * np.log(p[np.arange(B), y] + 1e-9)) / w.sum()
        mf = m.reshape(B, -1)
        gW2, gb2 = mf.T @ dz, dz.sum(0)
        dm = (dz @ self.W2.T).reshape(m.shape)
        mask = (g == m[:, :, None, :])
        dg = mask * dm[:, :, None, :]
        da = np.zeros_like(h)
        n = dg.shape[1] * POOL
        da[:, :n] = dg.reshape(B, n, F)
        dh = da * (h > 0)
        gW1 = np.einsum("bnk,bnf->kf", P, dh)
        gb1 = dh.sum((0, 1))
        return loss, [gW1, gb1, gW2, gb2]

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        net = cls()
        net.W1, net.b1, net.W2, net.b2 = d["W1"], d["b1"], d["W2"], d["b2"]
        return net


class _RandomEscaper:
    """Data-collection prey: the normal dog body, escaping at random moments, so the training
    frames include the dog's own turning and trotting."""

    def __init__(self):
        from .prey import DogPrey, NullDetector
        self.dog = DogPrey(NullDetector())
        self.last_gyro = 0.0

    def reset(self, rng):
        self.rng = rng
        self.dog.reset(rng)

    def step(self, img, gyro, dt, wall):
        if self.rng.random() < dt / 2.5:          # one random escape every ~2.5 s
            self.dog.det.step = lambda i, d, s=int(self.rng.choice([-1, 1])): (True, s, 1.0)
        else:
            self.dog.det.step = lambda i, d: (False, 0, 0.0)
        out = self.dog.step(img, gyro, dt, wall)
        return out


def collect(n_trials=60, seed0=10000):
    from .hunter import make_hunter
    from .world import run_trial, wrap  # noqa: F401
    X, Y = [], []
    hunters = ["fly", "proportional", "stealth"]
    for i in range(n_trials):
        prey = _RandomEscaper()
        r = run_trial(prey, make_hunter(hunters[i % 3]), seed0 + i, record=True)
        log = r["log"]
        for k in range(1, len(log)):
            f, f0 = log[k], log[k - 1]
            px, py, ph = f["prey"]
            hx, hy, _ = f["hunter"]
            b = wrap(math.atan2(hy - py, hx - px) - ph)
            closing = (f0["dist"] - f["dist"]) / 0.02
            threat = f["dist"] < 0.8 and closing > 0.03 and abs(b) < math.radians(165)
            X.append(np.stack([f["img"], f["img"] - f0["img"]]))
            Y.append(0 if not threat else (1 if b > 0 else 2))
    return np.array(X, np.float32), np.array(Y)


def train(epochs=12, batch=128, lr=3e-3, out=None):
    X, Y = collect()
    print("frames", len(Y), "class counts", np.bincount(Y, minlength=3))
    cw = len(Y) / (3 * np.maximum(np.bincount(Y, minlength=3), 1))
    rng = np.random.default_rng(1)
    perm = rng.permutation(len(Y))
    nv = len(Y) // 5
    va, tr = perm[:nv], perm[nv:]
    net = TinyCNN()
    ps = net.params()
    m = [np.zeros_like(p) for p in ps]
    v = [np.zeros_like(p) for p in ps]
    t = 0
    for ep in range(epochs):
        rng.shuffle(tr)
        tot = 0
        for s in range(0, len(tr), batch):
            ib = tr[s:s + batch]
            loss, gs = net.grads(X[ib], Y[ib], cw[Y[ib]])
            tot += loss * len(ib)
            t += 1
            for p, g, mi, vi in zip(ps, gs, m, v):
                mi *= 0.9; mi += 0.1 * g
                vi *= 0.999; vi += 0.001 * g * g
                p -= lr * (mi / (1 - 0.9 ** t)) / (np.sqrt(vi / (1 - 0.999 ** t)) + 1e-8)
        pv = net.predict(X[va]).argmax(1)
        bal = np.mean([np.mean(pv[Y[va] == c] == c) for c in range(3)])
        print(f"epoch {ep + 1}: train loss {tot / len(tr):.3f}  val balanced acc {bal:.3f}")
    net.save(out or default_weights())
    print("saved", out or default_weights(), "params", net.n_params)
    return net


if __name__ == "__main__":
    train()
