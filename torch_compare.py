import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from mlp import MLP

torch.set_default_dtype(torch.float64)   # match NumPy's precision


def build_torch_twin(np_net):
    """Build a PyTorch network with exactly the same weights as np_net."""
    layers = []
    L = len(np_net.W)

    for l in range(L):
        n_in, n_out = np_net.W[l].shape
        lin = nn.Linear(n_in, n_out)

        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(np_net.W[l].T))
            lin.bias.copy_(torch.from_numpy(np_net.b[l].ravel()))

        layers.append(lin)
        if l < L - 1:
            layers.append(nn.ReLU())

    layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)


if __name__ == "__main__":
    # --- same data as train.py ---
    X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
    y = y.reshape(-1, 1)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr).double()

    # --- two identical networks ---
    np_net = MLP([2, 16, 16, 1], activation="relu", seed=0)
    torch_net = build_torch_twin(np_net)

    lr, epochs, batch_size = 0.1, 200, 32
    optimizer = torch.optim.SGD(torch_net.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    rng = np.random.default_rng(0)
    np_losses, torch_losses = [], []

    for epoch in range(epochs):
        idx = rng.permutation(len(X_tr))           # one shuffle, shared by both

        for start in range(0, len(X_tr), batch_size):
            batch = idx[start:start + batch_size]

            # NumPy step
            np_net.forward(X_tr[batch])
            dW, db = np_net.backward(y_tr[batch])
            np_net.step(dW, db, lr)

            # PyTorch step
            optimizer.zero_grad()
            loss = loss_fn(torch_net(X_tr_t[batch]), y_tr_t[batch])
            loss.backward()
            optimizer.step()

        # full-train-set loss after each epoch
        np_losses.append(np_net.loss(np_net.forward(X_tr), y_tr))
        with torch.no_grad():
            torch_losses.append(loss_fn(torch_net(X_tr_t), y_tr_t).item())

        if epoch % 20 == 0:
            print(f"epoch {epoch}: NumPy {np_losses[-1]:.6f}   PyTorch {torch_losses[-1]:.6f}")

    diff = np.max(np.abs(np.array(np_losses) - np.array(torch_losses)))
    print(f"\nfinal loss  NumPy: {np_losses[-1]:.6f}   PyTorch: {torch_losses[-1]:.6f}")
    print(f"max difference over all epochs: {diff:.2e}")

    # --- plot ---
    plt.figure(figsize=(6, 4))
    plt.plot(np_losses, label="NumPy (from scratch)", linewidth=3)
    plt.plot(torch_losses, label="PyTorch", linestyle="--")
    plt.xlabel("epoch")
    plt.ylabel("train BCE loss")
    plt.title("NumPy MLP vs PyTorch: same init, same batches")
    plt.legend()
    plt.tight_layout()
    plt.savefig("numpy_vs_torch.png", dpi=150)
    plt.show()

    