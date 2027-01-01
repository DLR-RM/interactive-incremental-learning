"""Independent numpy implementation of the paper's equations (1)-(5). Imports nothing from the authors' library."""

import numpy as np


def matern52(a, b, length):
    """Matern kernel with nu = 5/2 for scalar inputs."""
    r = np.sqrt(5.0) * np.abs(np.subtract.outer(np.ravel(a), np.ravel(b))) / length
    return (1 + r + r**2 / 3) * np.exp(-r)


def block_diag(blocks):
    """(N, d, d) blocks to one (N d, N d) matrix."""
    n, d, _ = blocks.shape
    out = np.zeros((n * d, n * d))
    for i in range(n):
        out[i * d : (i + 1) * d, i * d : (i + 1) * d] = blocks[i]
    return out


def kmp(s, mu, sigma, s_test, length, lam1=0.1, lam2=1.0, alpha=1.0, jitter=1e-8):
    """Eqs. (2), (3), (4). Returns the mean (T, d) and the (T, d, d) blocks of total, epistemic, aleatoric covariance.

    The aleatoric term is computed as k* K^-1 (K^-1 + (lam2 Sigma)^-1)^-1 K^-1 k*^T, the line before (4) in the
    paper, rewritten without explicit inverses as k* K^-1 lam2 Sigma (K + lam2 Sigma)^-1 k*^T.
    """
    d = mu.shape[1]
    eye = np.eye(d)
    k_mat = np.kron(matern52(s, s, length), eye)
    k_star = np.kron(matern52(s_test, s, length), eye)
    big_sigma = block_diag(sigma)
    mean = (k_star @ np.linalg.solve(k_mat + lam1 * big_sigma, mu.reshape(-1))).reshape(-1, d)
    sol_total = np.linalg.solve(k_mat + lam2 * big_sigma, k_star.T)
    sol_ep = np.linalg.solve(k_mat + jitter * np.eye(len(k_mat)), k_star.T)
    al_right = lam2 * big_sigma @ sol_total
    t = len(np.ravel(s_test))
    total, epistemic, aleatoric = (np.zeros((t, d, d)) for _ in range(3))
    for i in range(t):
        sl = slice(i * d, (i + 1) * d)
        total[i] = alpha * (eye - k_star[sl] @ sol_total[:, sl])
        epistemic[i] = alpha * (eye - k_star[sl] @ sol_ep[:, sl])
        aleatoric[i] = alpha * (sol_ep[:, sl].T @ al_right[:, sl])
    return mean, total, epistemic, aleatoric


def rot_from_quat_wxyz(q):
    """Rotation matrix of a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def left_quat_matrix_wxyz(q):
    """Matrix L with L p = q * p (Hamilton product, w first)."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])


def frame_matrix(frame):
    """7x7 A and b of a frame (x, y, z, qw, qx, qy, qz)."""
    a = np.zeros((7, 7))
    a[:3, :3] = rot_from_quat_wxyz(frame[3:])
    a[3:, 3:] = left_quat_matrix_wxyz(frame[3:])
    b = np.zeros(7)
    b[:3] = frame[:3]
    return a, b


def fuse(means, covs, frames):
    """Eq. (1): product of the frames' Gaussians. means (P, T, 7), covs (P, T, 7, 7)."""
    prec_sum = 0
    weighted = 0
    for mean, cov, frame in zip(means, covs, frames):
        a, b = frame_matrix(frame)
        prec = np.linalg.inv(a @ cov @ a.T)
        prec_sum = prec_sum + prec
        weighted = weighted + np.einsum("tij,tj->ti", prec, mean @ a.T + b)
    cov = np.linalg.inv(prec_sum)
    return np.einsum("tij,tj->ti", cov, weighted), cov


def diag_only(cov):
    """Keep only the diagonal of each block (what the library does)."""
    return cov * np.eye(cov.shape[-1])


def stiffness(total, epistemic, aleatoric, c1=5e3, c2=1.5e-3, d_ep=1e3, d_al=1.0, reg=1.5e-3, reg_inside=True, axis=0):
    """Eq. (3) inverse and eq. (5) for one axis.

    reg_inside=True: d (Sigma + reg), as coded; False: d Sigma + reg, as written in the paper.
    """
    s_ep = np.trace(epistemic[:, :3, :3], axis1=1, axis2=2) / 3
    w1 = 1 / (1 + np.exp(-c1 * (s_ep - c2)))
    ep, al = epistemic[:, axis, axis], aleatoric[:, axis, axis]
    if reg_inside:
        g_ep, g_al = 1 / (d_ep * (ep + reg)), 1 / (d_al * (al + reg))
    else:
        g_ep, g_al = 1 / (d_ep * ep + reg), 1 / (d_al * al + reg)
    return 1 / (total[:, axis, axis] + reg), w1 * g_ep + (1 - w1) * g_al
