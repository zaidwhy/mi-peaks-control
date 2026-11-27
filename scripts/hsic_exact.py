"""Exact float64 value of the authors' hsic_normalized_cca (sigma=50, gaussian, eps=1e-5) in O(m r^2).

Each vector is treated as m one-dimensional samples, so its Gaussian kernel factors exactly through the
Taylor feature map phi_k(x) = exp(-z^2/2) z^k / sqrt(k!), z = x / sigma, so K = Phi Phi^T.
With Kc = K H and lam = eps*m, Woodbury gives Kc (Kc + lam I)^-1 = Phi A Psi^T, Psi = H Phi,
A = (lam I + Psi^T Phi)^-1, and sum(Rx * Ry^T) = trace(Rx Ry) = trace(Ax (Psi_x^T Phi_y) Ay (Psi_y^T Phi_x))."""
import numpy as np
from scipy.special import gammaln

def features(v, sigma=50., kmax=None):
    z = np.asarray(v, dtype=np.float64).ravel() / sigma
    if kmax is None: kmax = int(max(40, 2 * np.abs(z).max() ** 2 + 40))
    k = np.arange(kmax + 1)
    with np.errstate(divide="ignore", invalid="ignore"):  # z == 0 rows are set exactly below
        logabs = -0.5 * z[:, None] ** 2 + k[None, :] * np.log(np.abs(z))[:, None] - 0.5 * gammaln(k + 1)[None, :]
    sign = np.where((z[:, None] < 0) & (k[None, :] % 2 == 1), -1., 1.)
    phi = sign * np.exp(logabs)
    phi[z == 0, 0] = 1.; phi[z == 0, 1:] = 0.
    return phi

def factor(v, sigma=50., eps=1e-5):
    phi = features(v, sigma); m = phi.shape[0]
    psi = phi - phi.mean(0, keepdims=True)  # H Phi
    A = np.linalg.inv(eps * m * np.eye(phi.shape[1]) + psi.T @ phi)
    return phi, psi, A

def pxy(fx, fy):
    phx, psx, Ax = fx; phy, psy, Ay = fy
    return float(np.trace(Ax @ (psx.T @ phy) @ Ay @ (psy.T @ phx)))
