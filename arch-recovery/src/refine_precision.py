# Copyright 2020 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import time

import numpy as np

import jax
import jax.example_libraries.optimizers
import jax.numpy as jnp

from src.global_vars import *
from src.utils import matmul, which_is_zero
import src.utils as _utils
from src.find_witnesses import do_better_sweep

# Wall-clock budget for one get_more_points collection (seconds). The
# collection loop below has no natural iteration cap; on pathological
# victims the sweep acceptance rate collapses and the loop grinds
# essentially forever. Aborting here turns that into a clean failure so
# the caller can retry with a different seed.
GATHER_BUDGET = float(os.environ.get("REFINE_GATHER_BUDGET", 300))

def trim(hidden_layer, out, num_good):
    """
    Compute least squares in a robust-statistics manner.
    See Jagielski et al. 2018 S&P
    """
    lst, *rest = np.linalg.lstsq(hidden_layer, out)
    old = lst
    for _ in range(20):
        errs = np.abs(np.dot(hidden_layer, lst) - out)
        best_errs = np.argsort(errs)[:num_good]
        lst, *rest = np.linalg.lstsq(hidden_layer[best_errs], out[best_errs])
        if np.linalg.norm(old-lst) < 1e-9:
            return lst, best_errs
        old = lst
    return lst, best_errs

def improve_row_precision(args):
    """
    Improve the precision of an extracted row.
    We think we know where it is, but let's actually figure it out for sure.

    To do this, start by sampling a bunch of points near where we expect the line to be.
    This gives us a picture like this

                      X
                       X
                    
                   X
               X
                 X
                X

    Where some are correct and some are wrong.
    With some robust statistics, try to fit a line that fits through most of the points
    (in high dimension!)

                      X
                     / X
                    / 
                   X
               X  /
                 /
                X

    This solves the equation and improves the point for us.
    """
    (LAYER, known_T, known_A, known_B, row, did_again) = args
    print("Improve the extracted neuron number", row)
    # MODIFIED (user-authorized counting fix, 2026-09-11): pool workers query
    # the victim inside do_better_sweep, but each spawned process has its own
    # utils.query_count copy. Track the local delta and return it so the
    # parent can fold it into the real counter.
    _q0 = _utils.query_count

    print(np.sum(np.abs(known_A[:,row])))
    if np.sum(np.abs(known_A[:,row])) < 1e-8:
        return known_A[:,row], known_B[row], _utils.query_count - _q0
        

    def loss(x, r):
        hidden = known_T.forward(x, with_relu=True, np=jnp)
        dotted = matmul(hidden, jnp.array(known_A)[:,r], jnp.array(known_B)[r], np=jnp)
                
        return jnp.sum(jnp.square(dotted))

    loss_grad = jax.jit(jax.grad(loss))
    loss = jax.jit(loss)

    extended_T = known_T.extend_by(known_A, known_B)

    def get_more_points(NUM):
        """
        Gather more points. This procedure is really kind of ugly and should probably be fixed.
        We want to find points that are near where we expect them to be.

        So begin by finding preimages to points that are on the line with gradient descent.
        This should be completely possible, because we have d_0 input dimensions but 
        only want to control one inner layer.
        """
        print("Gather some more actual critical points on the plane")
        stepsize = .1
        critical_points = []
        # Cache Adam update kernels by LR. The previous code redefined @jax.jit
        # update() on every LR change of every GD batch, which compiled a new
        # XLA program each time (NUM=2*d0 batches for layer 0).
        _adam_cache = {}
        _gather_deadline = time.time() + GATHER_BUDGET
        while len(critical_points) <= NUM:
            if time.time() > _gather_deadline:
                raise RuntimeError(
                    "get_more_points: exceeded %.0fs budget (collected %d/%d"
                    " critical points); victim/seed is pathological for "
                    "refinement, aborting" % (GATHER_BUDGET, len(critical_points), NUM))
            # print("On this iteration I have ", len(critical_points), "critical points on the plane")
            points = np.random.normal(0, 1e3, size=(100,DIM,))
            
            lr = 10
            for step in range(5000):
                # Use JaX's built in optimizer to do this.
                # We want to adjust the LR so that we get a better solution
                # as we optimize. Probably there is a better way to do this,
                # but this seems to work just fine.

                # No queries involvd here.
                if step%1000 == 0:
                    lr *= .5
                    if lr not in _adam_cache:
                        init, opt_update, get_params = jax.example_libraries.optimizers.adam(lr)

                        @jax.jit
                        def update(i, opt_state, batch, _opt_update=opt_update):
                            return _opt_update(i, loss_grad(batch, row), opt_state)

                        _adam_cache[lr] = (init, update)
                    init, update = _adam_cache[lr]
                    opt_state = init(points)
                
                if step%100 == 0:
                    ell = loss(points, row)
                    if CHEATING:
                        # This isn't cheating, but makes things prettier
                        print(ell)
                    if ell < 1e-5:
                        break
                opt_state = update(step, opt_state, points)
                points = opt_state.packed_state[0][0]
                
            for point in points:
                # For each point, try to see where it actually is.

                # First, if optimization failed, then abort.
                if loss(point, row) > 1e-5:
                    continue

                if LAYER > 0:
                    # If wee're on a deeper layer, and if a prior layer is zero, then abort
                    if min(np.min(np.abs(x)) for x in known_T.get_hidden_layers(point)) < 1e-4:
                        print("is on prior")
                        continue
                    
                    
                #print("Stepsize", stepsize)
                tmp = query_count
                solution = do_better_sweep(offset=point,
                                           low=-stepsize,
                                           high=stepsize,
                                           known_T=known_T)
                #print("qs", query_count-tmp)
                if len(solution) == 0:
                    stepsize *= 1.1
                elif len(solution) > 1:
                    stepsize /= 2
                elif len(solution) == 1:
                    stepsize *= 0.98
                    potential_solution = solution[0]

                    hiddens = extended_T.get_hidden_layers(potential_solution)


                    this_hidden_vec = extended_T.forward(potential_solution)
                    this_hidden = np.min(np.abs(this_hidden_vec))
                    if min(np.min(np.abs(x)) for x in this_hidden_vec) > np.abs(this_hidden)*0.9:
                        critical_points.append(potential_solution)
                    else:
                        print("Reject it")
        # print("Finished with a total of", len(critical_points), "critical points")
        return critical_points


    critical_points_list = []
    for _ in range(1):
        NUM = known_A.shape[0]*2
        critical_points_list.extend(get_more_points(NUM))
        
        critical_points = np.array(critical_points_list)

        hidden_layer = known_T.forward(np.array(critical_points), with_relu=True)

        if CHEATING:
            out = np.abs(matmul(hidden_layer, A[LAYER],B[LAYER]))
            which_neuron = int(np.median(which_is_zero(0, [out])))
            print("NEURON NUM", which_neuron)

            crit_val_0 = out[:,which_neuron]
                
            print(crit_val_0)

            #print(list(np.sort(np.abs(crit_val_0))))
            print('probability ok',np.mean(np.abs(crit_val_0)<1e-8))

        crit_val_1 = matmul(hidden_layer, known_A[:,row], known_B[row])

        best = (None, 1e6)
        upto = 100

        for iteration in range(upto):
            # if iteration%1000 == 0:
                # print("ITERATION", iteration, "OF", upto)
            if iteration%2 == 0 or True:

                # Try 1000 times to make sure that we get at least one non-zero per axis
                # (subset size is capped at the pool size: get_more_points can
                # return as few as NUM+1 points when acceptance is low)
                for _ in range(1000):
                    randn = np.random.choice(len(hidden_layer), min(len(hidden_layer), NUM+2), replace=False)
                    if np.all(np.any(hidden_layer[randn] != 0, axis=0)):
                        break

                hidden = hidden_layer[randn]
                soln,*rest = np.linalg.lstsq(hidden, np.ones(hidden.shape[0]), rcond=None)
                
                
            else:
                randn = np.random.choice(len(hidden_layer), min(len(hidden_layer),hidden_layer.shape[1]+20), replace=False)
                soln,_ = trim(hidden_layer[randn], np.ones(hidden_layer.shape[0])[randn], hidden_layer.shape[1])


            crit_val_2 = matmul(hidden_layer, soln, None)-1
            
            quality = np.median(np.abs(crit_val_2))

            # if iteration%100 == 0:
                # print('quality', quality, best[1])
            
            if quality < best[1]:
                best = (soln, quality)

            if quality < 1e-10: break
            if quality < 1e-10 and iteration > 1e4: break
            if quality < 1e-8 and iteration > 1e5: break

        soln, _ = best

        # Robust outlier-rejection refit. The collected critical points can be
        # contaminated (a wrong-neuron kink that slipped through acceptance
        # caps the plain least-squares quality well above 1e-10, e.g. one bad
        # row in a 60-neuron layer). trim() iteratively refits on the
        # smallest-residual points; accept the refit only if the median
        # residual over all points actually improves.
        #
        # num_good is fixed at NUM+2 (2*d_prev+2 equations for d_prev
        # unknowns). This limits trimming power to the pool slack
        # len-(NUM+2) (1..100 depending on GD acceptance), but going lower is
        # dangerous: the pool points must collectively span the hidden-state
        # space, and an aggressive trim can shrink the kept set onto a
        # near-degenerate (rank-deficient) subset. Such a fit has tiny
        # residual on the pool yet a wrong normal in the unseen directions —
        # invisible to the median-residual acceptance (observed: layer-1
        # neuron 34, pool residual 1.8e-9 but direction error 8e-3).
        if best[1] > 1e-10 and len(hidden_layer) > NUM + 2:
            cand, _kept = trim(hidden_layer, np.ones(len(hidden_layer)),
                               NUM + 2)
            q = float(np.median(np.abs(matmul(hidden_layer, cand, None) - 1)))
            if q < best[1]:
                best = (cand, q)
                soln = cand

        if CHEATING:
            print("Compare", np.median(np.abs(crit_val_0)))
        print("Compare",
              np.median(np.abs(crit_val_1)),
              best[1])

        if np.all(np.abs(soln) > 1e-10):
            break

    # print('soln',soln)
    
    if np.any(np.abs(soln) < 1e-10):
        # A zero component means the fit could not determine it from the
        # collected points; fall back to the pre-refine component (rescaled)
        # below instead of aborting the whole attack.
        print("REFINE: zero component in soln; falling back to original row", row)
    
    rescale = np.median(soln/known_A[:,row])
    soln[np.abs(soln) < 1e-10] = known_A[:,row][np.abs(soln) < 1e-10] * rescale

    if CHEATING:
        other = A[LAYER][:,which_neuron]
        print("real / mine / diff")
        print(other/other[0])
        print(soln/soln[0])
        print(known_A[:,row]/known_A[:,row][0])
        print(other/other[0] - soln/soln[0])

    
    # Robust acceptance: score both the fitted soln and the original row by
    # their median residual on their best NUM+2 fit points. A contaminated
    # point batch makes BOTH look bad on the full set; the trimmed comparison
    # still rewards the truly-better hyperplane.
    def _trimmed_score(residuals):
        residuals = np.sort(np.abs(np.asarray(residuals, dtype=np.float64)))
        k = min(len(residuals), NUM + 2)
        return float(np.median(residuals[:k]))

    score_fit = _trimmed_score(matmul(hidden_layer, soln, None) - 1)
    score_orig = _trimmed_score(crit_val_1)
    if score_fit < score_orig:
        return soln, -1, _utils.query_count - _q0
    else:
        print("FAILED TO IMPROVE ACCURACY OF ROW", row)
        print(score_fit, 'vs', score_orig)
        return known_A[:,row], known_B[row], _utils.query_count - _q0


def improve_layer_precision(LAYER, known_T, known_A, known_B):
    # Refine rows sequentially: forked pool workers can deadlock when they
    # first invoke jax.jit inside this function (concurrent XLA client init
    # after fork). Sequential refine changes only the RNG stream (in-process
    # draws vs worker draws), not the recovery semantics.
    args = [(LAYER, known_T, known_A, known_B, row, False)
            for row in range(known_A.shape[1])]
    out = map(improve_row_precision, args)
    results = list(out)
    new_A = np.array([r[0] for r in results]).T
    new_B = np.array([r[1] for r in results])
    # MODIFIED (user-authorized counting fix, 2026-09-11): fold the workers'
    # victim-query deltas into the parent counter (pool workers each have
    # their own utils.query_count copy under Windows spawn).
    _utils.query_count += sum(r[2] for r in results)

    # print("HAVE", new_A, new_B)

    return new_A, new_B
