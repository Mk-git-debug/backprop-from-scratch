import numpy as np
import torch
import torch.nn as nn
from mlp import MLP


torch.set_default_dtype(torch.float64)   

def build_torch_twin(np_net):
    """Build a PyTorch network with exactly the same weights as np_net."""
    layers= []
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
    np_net = MLP([2, 16, 16, 1], activation="relu", seed=0)
    torch_net = build_torch_twin(np_net)
    print(torch_net)

    X = np.random.default_rng(1).normal(size=(5, 2))
    out_np = np_net.forward(X)
    out_torch = torch_net(torch.from_numpy(X)).detach().numpy()

    print("NumPy:", out_np.ravel())
    print("Torch:", out_torch.ravel())
    print("max difference:", np.max(np.abs(out_np - out_torch)))
