"""
Train a 10-class ReLU-FCN on MNIST for use as an attack target.

Usage:
    python train_models_mnist10.py <hidden_sizes> [seed] [--epochs N]

Examples:
    python train_models_mnist10.py 64-64-64 0
    python train_models_mnist10.py 64-64-64 1 --epochs 2

- Input dim fixed at 784; output dim fixed at 10 (classes 0-9).
- The network itself emits RAW logits (no softmax layer); softmax is applied
  only inside the training loss (cross-entropy). The attack sees raw outputs.
- Saves the model as models/{seed}_784-<hidden>-10.pkl (global_vars.py naming),
  parameters [A, B] with A[i]: (d_in, d_out), B[i]: (d_out,).
- Accuracy is NOT a goal; training is tuned for throughput so many network
  seeds can be produced cheaply for attack screening.
"""
import argparse
import gzip
import os
import pickle
import struct
import time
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


def matmul(a, b, c, np=jnp):
    if c is None:
        c = np.zeros(1)
    return np.dot(a, b) + c


def make_run(sizes):
    ops = [matmul] * (len(sizes) - 1)

    def run(x, A, B):
        for i, (op, a, b) in enumerate(zip(ops, A, B)):
            x = op(x, a, b)
            if i < len(sizes) - 2:
                x = x * (x > 0)
        return x

    return run


def build_network(sizes, seed):
    onp.random.seed(seed)
    A, B = [], []
    for a, b in zip(sizes, sizes[1:]):
        A.append(onp.random.normal(size=(a, b)) / (b ** 0.5))
        B.append(onp.zeros((b,)))
    return [A, B]


def main():
    parser = argparse.ArgumentParser(
        description="Train a 10-class ReLU-FCN on MNIST (raw-logit outputs).")
    parser.add_argument("hidden_sizes",
                        help="Dash-separated hidden widths, e.g. 64-64-64")
    parser.add_argument("seed", type=int, nargs="?", default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=0,
                        help="Cap total optimizer steps (fractional epoch); "
                             "0 = no cap (epochs only)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--balance-biases", action="store_true",
                        help="After training, reset each HIDDEN layer's bias "
                             "to -median(pre-activation over uniform inputs) "
                             "(fe2e balance_biases semantics) so every "
                             "neuron activates on ~50%% of random inputs; "
                             "output-layer bias stays trained")
    args = parser.parse_args()

    hidden = list(map(int, args.hidden_sizes.split("-")))
    sizes = [784] + hidden + [10]
    tag = "-".join(map(str, sizes))
    print(f"architecture: {tag}; 10-class MNIST; seed={args.seed}")

    X_train, y_train, X_test, y_test = load_mnist()
    print(f"train samples: {len(y_train)}; test samples: {len(y_test)}")

    rng = onp.random.RandomState(args.seed)
    params = build_network(sizes, args.seed)
    run = make_run(sizes)

    def loss(params_, inputs, targets):
        logits = run(inputs, params_[0], params_[1])
        logp = logits - jax.scipy.special.logsumexp(logits, axis=1,
                                                    keepdims=True)
        return -jnp.mean(logp[jnp.arange(inputs.shape[0]), targets])

    loss_grad = jax.grad(loss)
    init, opt_update, get_params = optimizers.adam(args.lr)

    @jax.jit
    def update(i, opt_state, batch_x, batch_y):
        params_ = get_params(opt_state)
        return opt_update(i, loss_grad(params_, batch_x, batch_y), opt_state)

    opt_state = init(params)
    step = 0
    t0 = time.time()
    done = False
    for epoch in range(args.epochs):
        if done:
            break
        perm = rng.permutation(len(y_train))
        X_e, y_e = X_train[perm], y_train[perm]
        for j in range(0, len(y_e), args.batch_size):
            bx = jnp.asarray(X_e[j:j + args.batch_size])
            by = jnp.asarray(y_e[j:j + args.batch_size])
            opt_state = update(step, opt_state, bx, by)
            step += 1
            if args.steps and step >= args.steps:
                done = True
                break
        params = get_params(opt_state)
        logits = onp.array(run(jnp.asarray(X_test), params[0], params[1]))
        acc = float(onp.mean(logits.argmax(axis=1) == y_test))
        print(f"epoch {epoch + 1}/{args.epochs} (step {step}): "
              f"test acc={acc:.4f} ({time.time() - t0:.1f}s)")

    if args.balance_biases:
        rng_b = onp.random.RandomState(args.seed + 100000)
        Xb = rng_b.uniform(-1.0, 1.0,
                           size=(100000, sizes[0]))
        Anp = [onp.asarray(w) for w in params[0]]
        Bnp = [onp.asarray(b) for b in params[1]]
        Y = Xb
        for i in range(len(Anp) - 1):          # hidden layers only
            Y = Y @ Anp[i]
            Bnp[i] = -onp.median(Y, axis=0)
            Y = Y + Bnp[i][onp.newaxis, :]
            Y = Y * (Y > 0)
        params = [Anp, Bnp]
        logits = onp.array(run(jnp.asarray(X_test), params[0], params[1]))
        acc = float(onp.mean(logits.argmax(axis=1) == y_test))
        print(f"post hidden-bias balancing: test acc={acc:.4f}")

    os.makedirs("models", exist_ok=True)
    path = f"models/{args.seed}_{tag}.pkl"
    with open(path, "wb") as f:
        pickle.dump(params, f)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
