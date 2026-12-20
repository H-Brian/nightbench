"""Small paired sensitivity study on recorded states. No robot or pretrained policy."""

import numpy as np


def neural(x, y, seed):
    # One hidden ReLU layer. Plain minibatch SGD with momentum, no weight decay.
    rng = np.random.default_rng(seed)
    w = rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], 32))
    v = rng.normal(0, np.sqrt(1 / 32), (32, y.shape[1]))
    b, c = np.zeros(32), np.zeros(y.shape[1])
    params = [w, b, v, c]
    velocity = [np.zeros_like(p) for p in params]
    for _ in range(25):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 128):
            ids = order[start : start + 128]
            batch = x[ids]
            h = np.maximum(0, batch @ w + b)
            grad = (h @ v + c - y[ids]) / len(ids)
            back = (grad @ v.T) * (h > 0)
            gradients = [batch.T @ back, back.sum(0), h.T @ grad, grad.sum(0)]
            for p, u, g in zip(params, velocity, gradients):
                u *= 0.9
                u -= 0.003 * g
                p += u
    return lambda z: np.maximum(0, z @ w + b) @ v + c


def study(state, action, episodes, active, published_std):
    ids = np.unique(episodes)
    n = len(ids) * 4 // 5
    train = np.isin(episodes, ids[:n])
    cols = list(range(active, active + 6))
    constant = np.flatnonzero(np.ptp(state, axis=0) == 0)
    if set(range(state.shape[1])) - set(constant) != set(cols):
        raise ValueError("Unexpected constant input channels")
    x = state.astype(float)
    x -= x[train].mean(0)
    if np.any(x[:, constant] != 0):
        raise ValueError("Constant inputs did not center exactly")
    std = x[train].std(0)
    std[12:14] = published_std[12:14]
    x /= std + 1e-8
    y = action[:, cols].astype(float)
    y = (y - y[train].mean(0)) / y[train].std(0)
    tx, ty = x[train], y[train]
    ex, ey = x[~train], y[~train]
    weights = np.linalg.solve(tx.T @ tx + 1e-3 * np.eye(tx.shape[1]), tx.T @ ty)
    models = {"ridge": lambda z: z @ weights}
    for seed in range(5):
        models[f"relu_{seed}"] = neural(tx, ty, seed)
    rows = []
    for model, predict in models.items():
        clean = predict(ex)
        for col, delta in [(active, 0)] + [
            (j, d) for j in (12, 13, active) for d in (0.0001, 0.001, 0.01, 0.2)
        ]:
            test = ex.copy()
            shift = delta / (std[col] + 1e-8)
            test[:, col] += shift
            out = predict(test)
            if col in constant:
                test[:, constant] = 0
                np.testing.assert_allclose(predict(test), clean, rtol=0, atol=1e-12)
            change = np.abs(out - clean).mean()
            error = np.abs(out - ey).mean()
            if not np.isfinite([error, change]).all():
                raise ValueError("Nonfinite model output")
            rows.append(
                {
                    "model": model,
                    "index": col if delta else None,
                    "delta": delta,
                    "shift": round(float(shift), 9),
                    "error": round(float(error), 9),
                    "change": round(float(change), 9),
                }
            )
    return {
        "train_episodes": n,
        "test_episodes": len(ids) - n,
        "train_frames": len(tx),
        "test_frames": len(ex),
        "runs": rows,
    }
