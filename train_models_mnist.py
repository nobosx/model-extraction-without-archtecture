"""
Train a binary-classification ReLU-FCN on MNIST for use as an attack target.

Usage:
    python train_models_mnist.py <hidden_sizes> <pos_digit> <neg_digit> [seed]

Examples:
    python train_models_mnist.py 128-64 3 8
    python train_models_mnist.py 256-128-64 0 1 42

- Input dim is fixed at 784 (28x28 flattened MNIST).
- Output dim is fixed at 1 (binary label in {0, 1}).
- ``hidden_sizes`` is a dash-separated list of intermediate widths, e.g. 128-64.
  The saved architecture tag is ``784-<hidden>-1``.
- ``pos_digit`` / ``neg_digit`` are the two MNIST classes (0-9) used as positive /
  negative examples (labels 1 and 0 respectively).
- Parameters are weights ``A`` and biases ``B`` only (ReLU has no trainable slopes).
"""
import argparse
import gzip
import os
import pickle
import struct
import urllib.request

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as onp
import jax
from jax import config
config.update("jax_enable_x64", True)
from jax.example_libraries import optimizers
import jax.numpy as jnp


MNIST_URLS = {
    "train_images": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
    "test_images": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
}
MNIST_DIR = os.path.join("data", "mnist")


def matmul(a, b, c, np=jnp):
    if c is None:
        c = np.zeros(1)
    return np.dot(a, b) + c


def relu(x):
    return x * (x > 0)


def _download(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        return
    print(f"Downloading {url} -> {path}")
    urllib.request.urlretrieve(url, path)


def _load_idx_images(path):
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"bad image magic: {magic}"
        data = onp.frombuffer(f.read(), dtype=onp.uint8)
        return data.reshape(n, rows * cols).astype(onp.float64) / 255.0


def _load_idx_labels(path):
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"bad label magic: {magic}"
        return onp.frombuffer(f.read(), dtype=onp.uint8).astype(onp.int64)


def load_mnist(data_dir=MNIST_DIR):
    paths = {}
    for key, url in MNIST_URLS.items():
        path = os.path.join(data_dir, os.path.basename(url))
        _download(url, path)
        paths[key] = path
    X_train = _load_idx_images(paths["train_images"])
    y_train = _load_idx_labels(paths["train_labels"])
    X_test = _load_idx_images(paths["test_images"])
    y_test = _load_idx_labels(paths["test_labels"])
    return X_train, y_train, X_test, y_test


def filter_binary(X, y, pos_digit, neg_digit):
    """Keep only ``pos_digit`` / ``neg_digit``; map to labels 1 / 0."""
    mask = (y == pos_digit) | (y == neg_digit)
    X_bin = X[mask]
    y_bin = (y[mask] == pos_digit).astype(onp.float64)
    return X_bin, y_bin


def build_network(sizes, seed):
    """Initialize weights/biases; bias shape ``(b,)`` matches ``train_models.py``."""
    onp.random.seed(seed)
    A, B = [], []
    for a, b in zip(sizes, sizes[1:]):
        A.append(onp.random.normal(size=(a, b)) / (b ** 0.5))
        B.append(onp.zeros((b,)))
    return [A, B]


def make_run(sizes):
    ops = [matmul] * (len(sizes) - 1)

    def run(x, A, B):
        for i, (op, a, b) in enumerate(zip(ops, A, B)):
            x = op(x, a, b)
            if i < len(sizes) - 2:
                x = relu(x)
        return x

    return run


def accuracy(logits, targets):
    preds = (logits.flatten() >= 0.5).astype(onp.float64)
    return float(onp.mean(preds == targets))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a binary ReLU-FCN on two MNIST digit classes.")
    parser.add_argument(
        "hidden_sizes",
        help="Dash-separated hidden widths, e.g. 128-64 or 256-128-64")
    parser.add_argument("pos_digit", type=int, choices=range(10),
                        help="Positive class digit (label 1)")
    parser.add_argument("neg_digit", type=int, choices=range(10),
                        help="Negative class digit (label 0)")
    parser.add_argument("seed", type=int, nargs="?", default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Number of training epochs (default: 20)")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Mini-batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Adam learning rate (default: 3e-4)")
    parser.add_argument("--data-dir", default=MNIST_DIR,
                        help="Directory for MNIST files")
    parser.add_argument("--out-dir", default="models",
                        help="Directory to save the trained model pickle")
    args = parser.parse_args()
    if args.pos_digit == args.neg_digit:
        parser.error("pos_digit and neg_digit must be different")
    return args


def train_once(sizes, X_train, y_train, X_test, y_test, seed, epochs, batch_size, lr):
    """Initialize a fresh network with ``seed`` and train for ``epochs`` epochs."""
    rng = onp.random.RandomState(seed)
    perm = rng.permutation(len(y_train))
    X_train = X_train[perm].copy()
    y_train = y_train[perm].copy()

    params = build_network(sizes, seed)
    run = make_run(sizes)

    def loss(params_, inputs, targets):
        logits = run(inputs, params_[0], params_[1])
        return jnp.mean((targets - logits.flatten()) ** 2)

    loss_grad = jax.grad(loss)
    init, opt_update, get_params = optimizers.adam(lr)

    @jax.jit
    def update(i, opt_state, batch_x, batch_y):
        params_ = get_params(opt_state)
        return opt_update(i, loss_grad(params_, batch_x, batch_y), opt_state)

    opt_state = init(params)
    step = 0
    BS = batch_size
    n_train = len(y_train)

    for epoch in range(epochs):
        perm = rng.permutation(n_train)
        X_train, y_train = X_train[perm], y_train[perm]

        for j in range(0, n_train, BS):
            batch_x = X_train[j:j + BS]
            batch_y = y_train[j:j + BS]
            opt_state = update(step, opt_state, batch_x, batch_y)
            params = get_params(opt_state)
            step += 1

        train_logits = onp.array(run(X_train, params[0], params[1]))
        test_logits = onp.array(run(X_test, params[0], params[1]))
        train_loss = float(onp.mean((y_train - train_logits.flatten()) ** 2))
        test_loss = float(onp.mean((y_test - test_logits.flatten()) ** 2))
        train_acc = accuracy(train_logits, y_train)
        test_acc = accuracy(test_logits, y_test)
        print(f"epoch {epoch + 1:3d}/{epochs}: "
              f"train_loss={train_loss:.6f} train_acc={train_acc:.4f}  "
              f"test_loss={test_loss:.6f} test_acc={test_acc:.4f}")

    return params


def main():
    args = parse_args()
    hidden = list(map(int, args.hidden_sizes.split("-")))
    if any(h <= 0 for h in hidden):
        raise ValueError("hidden widths must be positive")
    sizes = [784] + hidden + [1]
    print(f"architecture: {'-'.join(map(str, sizes))}")
    print(f"binary task: digit {args.pos_digit} (pos/1) vs "
          f"digit {args.neg_digit} (neg/0); seed={args.seed}")

    X_train_all, y_train_all, X_test_all, y_test_all = load_mnist(args.data_dir)
    X_train, y_train = filter_binary(
        X_train_all, y_train_all, args.pos_digit, args.neg_digit)
    X_test, y_test = filter_binary(
        X_test_all, y_test_all, args.pos_digit, args.neg_digit)
    print(f"train samples: {len(y_train)} "
          f"(pos={int(y_train.sum())}, neg={int(len(y_train) - y_train.sum())})")
    print(f"test  samples: {len(y_test)} "
          f"(pos={int(y_test.sum())}, neg={int(len(y_test) - y_test.sum())})")

    print(f"\n=== training (init seed={args.seed}) ===")
    params = train_once(
        sizes, X_train, y_train, X_test, y_test,
        seed=args.seed, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr)

    os.makedirs(args.out_dir, exist_ok=True)
    tag = "-".join(map(str, sizes))
    file_name = os.path.join(
        args.out_dir,
        f"{args.seed}_mnist_{args.pos_digit}v{args.neg_digit}_{tag}.pkl")
    # Alias matching train_models.py / global_vars.py naming: {seed}_{sizes}.pkl
    alias = os.path.join(args.out_dir, f"{args.seed}_{tag}.pkl")
    with open(file_name, "wb") as f:
        pickle.dump(params, f)
    with open(alias, "wb") as f:
        pickle.dump(params, f)
    print(f"saved {file_name}")
    print(f"saved alias {alias}")


if __name__ == "__main__":
    main()
