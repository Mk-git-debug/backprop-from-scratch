import numpy as np
from mlp import MLP


def numerical_grad(net, X, y, P, eps=1e-5):
    """Finite-difference gradient of the loss w.r.t. one parameter array P."""
    grad = np.zeros_like(P)
    for idx in np.ndindex(P.shape):
        old = P[idx]

        P[idx] = old + eps
        loss_plus = net.loss(net.forward(X), y)

        P[idx] = old - eps
        loss_minus = net.loss(net.forward(X), y)

        P[idx] = old
        grad[idx] = (loss_plus - loss_minus) / (2 * eps)

    return grad


def relative_error(a, n):
    return np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n))


def gradient_check(layer_sizes=(2, 3, 3, 1), activation="tanh", seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(10, layer_sizes[0]))
    y = rng.integers(0, 2, size=(10, 1))

    net = MLP(list(layer_sizes), activation=activation, seed=seed)

    net.forward(X)
    dW, db = net.backward(y)

    errors = []
    for l in range(len(net.W)):
        err_W = relative_error(dW[l], numerical_grad(net, X, y, net.W[l]))
        err_b = relative_error(db[l], numerical_grad(net, X, y, net.b[l]))
        print(f"layer {l}: rel. error W = {err_W:.2e}   b = {err_b:.2e}")
        errors += [err_W, err_b]

    return max(errors)


if __name__ == "__main__":
    worst = gradient_check()
    print(f"\nworst relative error: {worst:.2e}")
    print("PASS" if worst < 1e-7 else "FAIL")