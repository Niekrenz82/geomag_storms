"""Figure and worked numbers for nn_basics.tex.

Run from the repository root:  uv run python docs/nn_basics/make_figures.py
Writes figures/fig_likelihood.pdf and prints every number used in the hand-worked examples.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, LIGHT = "#2a78d6", "#eb6834", "#52514e", "#b9b8b2"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
    "grid.linewidth": 0.6, "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.bbox": "tight", "font.family": "serif",
})


def softplus(a):
    return np.log1p(np.exp(a))


def sigmoid(a):
    return 1 / (1 + np.exp(-a))


def gpd_nll(z, sigma, xi):
    """Negative log-likelihood of one GPD excess (xi != 0)."""
    return np.log(sigma) + (1 + 1 / xi) * np.log1p(xi * z / sigma)


def gpd_quantile(p, sigma, xi):
    return sigma / xi * ((1 - p) ** (-xi) - 1)


# ------------------------------------------------------------------ the running example (same as eqrn_insurance)
# x ~ U(-1, 1),  Z | x ~ GPD(sigma(x) = exp(0.3 + x), xi = 0.5)
XI = 0.5
rng = np.random.default_rng(1)
n = 2000
x = rng.uniform(-1, 1, n)
sigma_true = np.exp(0.3 + x)
z = gpd_quantile(rng.uniform(size=n), sigma_true, XI)  # inverse-CDF sampling

grid_x = np.linspace(-1, 1, 200)
in_bin = np.abs(x - 0.5) < 0.1
grid_s = np.linspace(0.6, 6, 300)
mean_nll = np.array([gpd_nll(z[in_bin], s, XI).mean() for s in grid_s])
print(f"points with x in [0.4, 0.6]: {in_bin.sum()}, NLL minimised at sigma = {grid_s[mean_nll.argmin()]:.2f}"
      f" (true sigma(0.5) = {np.exp(0.8):.2f})")

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
axes[0].plot(x, z, ".", markersize=2, color=LIGHT, label="simulated excesses $z$")
axes[0].plot(grid_x, gpd_quantile(0.5, np.exp(0.3 + grid_x), XI), color=BLUE, label="true median")
axes[0].plot(grid_x, gpd_quantile(0.9, np.exp(0.3 + grid_x), XI), color=ORANGE, label="true 0.9 quantile")
axes[0].axvspan(0.4, 0.6, color=BLUE, alpha=0.08)
axes[0].set(ylim=(0, 25), xlabel="covariate $x$", ylabel="excess $z$", title="(a) Data: the spread grows with $x$")
axes[0].legend(loc="upper left", fontsize=7)
axes[1].plot(grid_s, mean_nll, color=BLUE)
axes[1].axvline(np.exp(0.8), color=ORANGE, linestyle="--", linewidth=1)
axes[1].text(np.exp(0.8) + 0.1, mean_nll.max() * 0.98, r"true $\sigma(0.5)=2.23$", color=ORANGE, fontsize=7,
             va="top")
axes[1].set(xlabel=r"candidate $\sigma$", ylabel="average NLL",
            title=r"(b) NLL for points with $x\approx0.5$")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_likelihood.pdf")
plt.close(fig)

# ------------------------------------------------------------------ hand example: one forward + backward pass
print("\n--- tiny network, one data point ---")
xx, zz = 0.5, 2.0
w1, b1, w2, b2 = 1.0, 0.0, -1.0, 0.2
v1, v2, c = 0.8, 0.5, 0.3
lr = 0.5
s1, s2 = w1 * xx + b1, w2 * xx + b2
h1, h2 = max(s1, 0), max(s2, 0)
a = v1 * h1 + v2 * h2 + c
sig = softplus(a)
loss = gpd_nll(zz, sig, XI)
print(f"s1 = {s1:.3f}, h1 = {h1:.3f};  s2 = {s2:.3f}, h2 = {h2:.3f}")
print(f"a = {a:.3f}, sigma = softplus(a) = {sig:.4f}, loss = {loss:.4f}")
# backward pass (chain rule)
dl_dsig = 1 / sig - (1 + 1 / XI) * (XI * zz / sig**2) / (1 + XI * zz / sig)
dsig_da = sigmoid(a)
dl_da = dl_dsig * dsig_da
grads = {"v1": dl_da * h1, "v2": dl_da * h2, "c": dl_da,
         "w1": dl_da * v1 * (1.0 if s1 > 0 else 0.0) * xx, "b1": dl_da * v1 * (1.0 if s1 > 0 else 0.0),
         "w2": dl_da * v2 * (1.0 if s2 > 0 else 0.0) * xx}
print(f"dl/dsigma = {dl_dsig:.4f}, dsigma/da = sigmoid(a) = {dsig_da:.4f}, dl/da = {dl_da:.4f}")
print("gradients:", {k: round(v, 4) for k, v in grads.items()})
v1n, cn, w1n, b1n = v1 - lr * grads["v1"], c - lr * grads["c"], w1 - lr * grads["w1"], b1 - lr * grads["b1"]
s1n = w1n * xx + b1n
an = v1n * max(s1n, 0) + v2 * h2 + cn
sign = softplus(an)
print(f"after one step (lr={lr}): v1 = {v1n:.4f}, c = {cn:.4f}, w1 = {w1n:.4f}, b1 = {b1n:.4f}")
print(f"  new a = {an:.4f}, sigma = {sign:.4f}, loss = {gpd_nll(zz, sign, XI):.4f}")

# ------------------------------------------------------------------ real hourly data, 10 May 2024, 14-23 UT
cols = {0: "year", 1: "doy", 2: "hour", 16: "bz", 24: "v", 40: "dst"}
d = pd.read_csv(ROOT / "data/omni/omni2_2024.dat", sep=r"\s+", header=None, usecols=list(cols)).rename(columns=cols)
d = d[(d.doy == 131) & (d.hour >= 14)].reset_index(drop=True)
d["vbs"] = d.v * d.bz.clip(upper=0).abs() * 1e-3

print("\n--- CNN: filter (-1/3, -1/3, -1/3), bias -5, ReLU, on hourly Bz ---")
k, b = np.array([-1, -1, -1]) / 3, -5.0
for t in range(len(d)):
    if t >= 2:
        s = k @ d.bz.values[t - 2:t + 1] + b
        print(f"hour {d.hour[t]:2d}: Bz = {d.bz[t]:6.1f}  window mean Bz = {d.bz.values[t-2:t+1].mean():6.2f}"
              f"  s = {s:6.2f}  feature = {max(s, 0):5.2f}")
    else:
        print(f"hour {d.hour[t]:2d}: Bz = {d.bz[t]:6.1f}")

print("\n--- toy LSTM (one cell, hand-picked weights), input u = V*Bs / 10 ---")
# forget gate fixed near 0.9, input gate opens with u, candidate g = tanh(u), output gate fixed at 0.9
bf, wi, bi, bo = 2.2, 4.0, -2.0, 2.2
c_state, h = 0.0, 0.0
for t in range(len(d)):
    u = d.vbs[t] / 10
    f = sigmoid(bf)
    i = sigmoid(wi * u + bi)
    g = np.tanh(u)
    c_state = f * c_state + i * g
    o = sigmoid(bo)
    h = o * np.tanh(c_state)
    print(f"hour {d.hour[t]:2d}: u = {u:5.2f}  f = {f:.2f}  i = {i:.2f}  g = {g:.2f}  c = {c_state:.2f}"
          f"  h = {h:.2f}   (Dst = {d.dst[t]})")

# ------------------------------------------------------------------ sizes of the example architectures (Section 5)
print("\n--- example architectures: 4 covariates x 72 hours -> (a1, a2) ---")
C, T = 4, 72


def dense(n_in, n_out):
    """Weights of a fully connected layer (matrix + bias)."""
    return n_out * (n_in + 1)


print(f"MLP 288 -> 64 -> 2: first layer {dense(C * T, 64)}, total {dense(C * T, 64) + dense(64, 2)}")

length, channels, rf, jump, total = T, C, 1, 1, 0  # rf = receptive field in hours, jump = input hours per step
for name, kind, m, k in [("conv1", "conv", 16, 5), ("pool", "pool", None, 2), ("conv2", "conv", 32, 5)]:
    w = m * (channels * k + 1) if kind == "conv" else 0
    length, channels = (length - k + 1, m) if kind == "conv" else (length // k, channels)
    rf += (k - 1) * jump
    jump *= k if kind == "pool" else 1
    total += w
    print(f"{name}: shape {channels} x {length}, weights {w}, receptive field {rf} h")
total += dense(channels, 16) + dense(16, 2)
print(f"global max pool -> {channels}; dense 16: {dense(channels, 16)}; output: {dense(16, 2)}; CNN total {total}")

H = 32
lstm = 4 * (H * C + H * H + H)
print(f"LSTM layer H={H}: {lstm} weights (PyTorch, two biases: {4 * (H * C + H * H + 2 * H)}); "
      f"total {lstm + dense(H, 16) + dense(16, 2)}")
print(f"gradient along 24 steps: 0.9^24 = {0.9**24:.3f}, 0.98^24 = {0.98**24:.3f}, 0.5^24 = {0.5**24:.1e}")
print("wrote", FIG_DIR / "fig_likelihood.pdf")
