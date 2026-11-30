import numpy as np


def relu(z):
    return np.maximum(0, z)

def relu_grad(z):
    return (z > 0).astype(float)

def tanh_grad(z):
    return 1 - np.tanh(z) ** 2

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


ACTIVATIONS = {
    "relu": (relu, relu_grad),
    "tanh": (np.tanh, tanh_grad),
}


class MLP:
    def __init__(self, layer_sizes, activation="relu", seed=0):
        self.layer_sizes = layer_sizes
        self.rng = np.random.default_rng(seed)
        self.act, self.act_grad = ACTIVATIONS[activation]
        self.W, self.b = [], []

        scale_factor = 2 if activation == "relu" else 1

        for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            W = self.rng.normal(size=(n_in, n_out)) * np.sqrt(scale_factor / n_in)
            b = np.zeros((1, n_out))
            self.W.append(W)
            self.b.append(b)

    def forward(self, X):
        self.As = [X]
        self.Zs = []
        A = X
        L = len(self.W)

        for l in range(L):
            Z = A @ self.W[l] + self.b[l]
            if l < L - 1:
                A = self.act(Z)
            else:
                A = sigmoid(Z)
            self.Zs.append(Z)
            self.As.append(A)

        return A

    def loss(self, y_hat, y):
        y_hat = np.clip(y_hat, 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

    def backward(self, y):
        m = y.shape[0]
        L = len(self.W)
        dW = [None] * L
        db = [None] * L

        dZ = (self.As[-1] - y) / m
        #dZ = dA

        for l in reversed(range(L)):
            dW[l] = self.As[l].T @ dZ
            db[l] = np.sum(dZ, axis=0, keepdims=True)
            if l > 0:
                dA = dZ @ self.W[l].T
                dZ = dA * self.act_grad(self.Zs[l - 1])

        return dW, db

    def step(self, dW, db, lr):
        for l in range(len(self.W)):
            self.W[l] -= lr * dW[l]
            self.b[l] -= lr * db[l]


if __name__ == "__main__":
    net = MLP([2, 16, 16, 1], activation="relu")
    X = np.random.default_rng(1).normal(size=(5, 2))
    y = np.array([[1], [0], [1], [0], [1]])

    y_hat = net.forward(X)
    print("y_hat shape:", y_hat.shape)
    print("Zs:", [z.shape for z in net.Zs])
    print("As:", [a.shape for a in net.As])
    print("loss:", net.loss(y_hat, y))

    dW, db = net.backward(y)
    for l in range(len(net.W)):
        print(f"layer {l}: W {net.W[l].shape} dW {dW[l].shape} | b {net.b[l].shape} db {db[l].shape}")

    # quick sanity check: train on these 5 points, loss should drop
    for i in range(200):
        y_hat = net.forward(X)
        dW, db = net.backward(y)
        net.step(dW, db, lr=0.5)
    print("loss after 200 steps:", net.loss(net.forward(X), y))