"""
ReLU version of recovering the last two layers with a guessed width d' of the
last hidden layer.

Given a (possibly truncated/extended) prefix network known_T whose last layer is
the candidate last hidden layer with d' neurons (signs assumed already correct),
verify whether relu(h) of the prefix and the network output satisfy a linear
relation: solve least squares on design rows [relu(h), 1.0] (d'+1 unknowns,
4*d' samples) and report the residual. The residual collapses iff d' equals the
true width of the last hidden layer.
"""
import numpy as np

from src.global_vars import *
from src.utils import run


def recover_ws_bs(known_T, layer_id, output_dim=None):
    # layer_id indexes the output weight layer; for unknown-arch attacks pass output_dim explicitly.
    if output_dim is None:
        assert layer_id == len(sizes) - 2 and layer_id + 1 == len(sizes) - 1
        output_dim = sizes[layer_id + 1]
    neuron_num = known_T.A[-1].shape[1]

    def make_row(h):
        row = np.zeros((1, neuron_num + 1), dtype=np.float64)
        row[0, :neuron_num] = np.maximum(h[0], 0.0)
        row[0, neuron_num] = 1.0
        return row

    def pick_good_point(neuron_id, which_side, tol=0.1, index=0):
        cnt = 0
        test_number = 10**3
        while True:
            x = np.random.normal(loc=0, scale=1, size=(1, DIM))
            h = known_T.forward(x, with_relu=False)
            if np.all(np.abs(h) > tol) and h[0][neuron_id] * which_side > 0:
                break

            cnt += 1
            if cnt >= test_number and h[0][neuron_id] * which_side > 0:
                break
        y = run(x)[0][index]
        return make_row(h), y

    # extracted weights in last layer
    ws_matrix_inLastLayer = []
    bs_vector_inLastLayer = []
    errors_inLastLayer = []

    for index in range(output_dim):
        hs = []
        ys = []
        for i in range(neuron_num):
            for j in range(4):
                row_p, yi_p = pick_good_point(neuron_id=i, which_side=1, tol=0.1, index=index)
                hs.append(np.squeeze(row_p))
                ys.append(yi_p)

        # Always compute residual ourselves: np.linalg.lstsq leaves residuals empty
        # when the design matrix is rank-deficient (e.g. over-guessed width).
        a = np.array(hs, dtype=np.float64)
        b = np.array(ys, dtype=np.float64)[:, np.newaxis]
        soln, *_ = np.linalg.lstsq(a, b, rcond=None)
        residual = float(np.sum((b - a @ soln) ** 2))

        ws_matrix_inLastLayer.append(np.squeeze(soln[0:neuron_num]))
        bs_vector_inLastLayer.append(soln[neuron_num][0])
        errors_inLastLayer.append(residual)

    ws_matrix_inLastLayer = np.array(ws_matrix_inLastLayer, dtype=np.float64).T
    bs_vector_inLastLayer = np.array(bs_vector_inLastLayer)[np.newaxis, :]
    errors_inLastLayer = np.array(errors_inLastLayer)

    return ws_matrix_inLastLayer, bs_vector_inLastLayer, errors_inLastLayer


def recovery_of_last_two_layers(known_T, layer_id, output_dim=None):
    ex_ws_in_last_layer, ex_bs_in_last_layer, errors_in_last_layer = recover_ws_bs(
        known_T=known_T, layer_id=layer_id, output_dim=output_dim)
    return ex_ws_in_last_layer, ex_bs_in_last_layer, errors_in_last_layer
