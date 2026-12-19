"""Mini-batch Adam for a two-layer ReLU regression model."""

import numpy as np


def predict(train_x, train_y, test_x, seed):
    rng = np.random.default_rng(seed)
    sizes = (6, 64, 64, 6)
    params = []
    for ni, no in zip(sizes, sizes[1:]):
        bound = np.sqrt(6 / (ni + no))
        params.extend([rng.uniform(-bound, bound, (ni, no)), np.zeros(no)])
    w, b, v, c, u, d = params
    moment = [np.zeros_like(p) for p in params]
    velocity = [np.zeros_like(p) for p in params]
    draws = rng.integers(len(train_x), size=(1000, 128))
    for t, ids in enumerate(draws, 1):
        X = train_x[ids]
        H = np.maximum(X @ w + b, 0.0)
        J = np.maximum(H @ v + c, 0.0)
        e = (J @ u + d - train_y[ids]) / len(ids)
        a = (e @ u.T) * (J > 0)
        z = (a @ v.T) * (H > 0)
        gradients = [
            X.T @ z,
            z.sum(axis=0),
            H.T @ a,
            a.sum(axis=0),
            J.T @ e,
            e.sum(axis=0),
        ]
        step = 0.001 * np.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        eps = 1e-8 * np.sqrt(1 - 0.999**t)
        for p, m, s, g in zip(params, moment, velocity, gradients):
            m *= 0.9
            m += 0.1 * g
            s *= 0.999
            s += 0.001 * g * g
            p -= step * m / (np.sqrt(s) + eps)
    return np.maximum(np.maximum(test_x @ w + b, 0.0) @ v + c, 0.0) @ u + d
