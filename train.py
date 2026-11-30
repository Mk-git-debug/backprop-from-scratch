import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from mlp import MLP

# data---

X, y =make_moons(n_samples= 500, noise=0.2, random_state=42)
y = y.reshape(-1,1)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size = 0.2, stratify=y, random_state=42
)

# settings--- 
net = MLP([2,16,16,1], activation = "relu", seed = 0)
lr = 0.1
epochs = 200
batch_size = 32
rng = np.random.default_rng(0)

train_losses, val_losses= [], []

def accuracy(net, X, y):
    y_hat = net.forward(X)
    return np.mean((y_hat > 0.5) == y)

# Training loop

for epoch in range (epochs):
    idx = rng.permutation(len(X_train))

    for start in range(0, len(X_train), batch_size):
        batch = idx[start:start + batch_size]
        X_b, y_b = X_train[batch], y_train[batch]

        net.forward(X_b)
        dW, db = net.backward(y_b)
        net.step(dW, db, lr)

    train_losses.append(net.loss(net.forward(X_train), y_train))
    val_losses.append(net.loss(net.forward(X_val), y_val))

    if epoch % 20 == 0:
        print(f"epoch {epoch}: train {train_losses[-1]:.4f}  val {val_losses[-1]:.4f}")

    print(f"\nfinal train acc: {accuracy(net, X_train, y_train):.3f}")
    print(f" final val acc: {accuracy(net, X_val, y_val):.3f}")

# loss curve plot
plt.figure (figsize=(6,4))
plt.plot(train_losses, label="train")
plt.plot(val_losses, label="validation")
plt.xlabel("epoch")
plt.ylabel("BCE loss")
plt.title("NumPy MLP on make_moons")
plt.legend()
plt.tight_layout()
plt.savefig("loss_curves.png", dpi=150)

# plot 2
xx, yy = np.meshgrid(np.linspace(-1.5, 2.5, 300), np.linspace(-1.0,1.5,300))
grid = np.c_[xx.ravel(), yy.ravel()]
probs = net.forward(grid).reshape(xx.shape)

plt.figure(figsize=(6, 4))
plt.contourf(xx, yy, probs, levels=20, cmap="RdBu", alpha=0.6)
plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdBu", edgecolors="k", s=15)
plt.title("Decision boundary")
plt.tight_layout()
plt.savefig("decision_boundary.png", dpi=150)

plt.show()
                                  