"""Check hsic_exact against a direct float64 computation of the authors' hsic_normalized_cca, and print the
authors' float32 value for the same 8B token (kaggle/run1/out/p000.npz). Run from the repo root."""
import sys, numpy as np
sys.path.insert(0, "scripts")
from hsic_exact import factor, pxy

def direct(x, y, sigma=50., eps=1e-5):
    m = len(x); H = np.eye(m) - 1.0 / m
    def ratio(v):
        Kc = np.exp(-(v[:, None] - v[None, :]) ** 2 / (2 * sigma * sigma)) @ H
        return Kc @ np.linalg.inv(Kc + eps * m * np.eye(m))
    return float(np.sum(ratio(x) * ratio(y).T))

z = np.load("kaggle/run1/out/p000.npz")
for t in (0, 100, 300):
    x, g = z["reps"][t].astype(np.float64), z["gold"].astype(np.float64)
    a, b = direct(x, g), pxy(factor(x), factor(g))
    print(f"token {t}: direct float64 {a:.8f}  exact {b:.8f}  difference {abs(a - b):.1e}")
