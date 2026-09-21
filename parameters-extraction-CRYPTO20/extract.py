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

import sys
import random
import traceback
import time
import numpy.linalg
import pickle
import multiprocessing as mp
import os
import signal

import numpy as np

from src.utils import matmul, KnownT, check_quality, run, run_full
import src.global_vars as gvars
from src.find_witnesses import sweep_for_critical_points
import src.refine_precision as refine_precision
import src.layer_recovery as layer_recovery
import src.sign_recovery as sign_recovery
from src.global_vars import *

# Optional separate attack seed: `--seed N` re-seeds the attack's RNGs after
# global_vars has loaded the victim model keyed by the model seed (argv[2]).
# When omitted the attack seed equals the model seed (legacy behavior,
# unchanged); when given as the model seed the behavior is also identical
# (re-seeding with the same value).
if "--seed" in sys.argv:
    _attack_seed = int(sys.argv[sys.argv.index("--seed") + 1])
    np.random.seed(_attack_seed)
    random.seed(_attack_seed)
    print(f"set attack random seed to {_attack_seed} "
          f"(model seed {sys.argv[2]})")

#####################################################################
##          MAIN FUNCTION. This is where it all happens.           ##
#####################################################################

FINAL_LAYER_IO_COUNT = 10 ** 4


def collect_random_io(n=FINAL_LAYER_IO_COUNT):
    """Draw n random Gaussian inputs and query the true network."""
    ins = np.random.normal(0, 1, (n, DIM))
    outs = run(ins)
    return ins, outs


def run_full_attack():
    extracted_normals = []
    extracted_biases = []

    known_T = KnownT(extracted_normals, extracted_biases)

    attack_t0 = time.time()

    for layer_num in range(0,len(A)-1):
        # For each layer of the network ...
        layer_t0 = time.time()
        layer_q0 = gvars.query_count

        # First setup the critical points generator
        critical_points = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, known_T)

        # Extract weights corresponding to those critical points
        extracted_normal, extracted_bias, mask = layer_recovery.compute_layer_values(critical_points,
                                                                                     known_T, 
                                                                                     layer_num)
        t_rows = time.time()
        print("[STATS] layer %d: weight/normal recovery (critical points + clustering) took %.1fs"
              % (layer_num, t_rows-layer_t0))

        # Report how well we're doing
        check_quality(layer_num, extracted_normal, extracted_bias)

        # Now, make them more precise
        extracted_normal, extracted_bias = refine_precision.improve_layer_precision(layer_num,
                                                                                    known_T, extracted_normal, extracted_bias)
        t_refine = time.time()
        print("[STATS] layer %d: precision refinement took %.1fs"
              % (layer_num, t_refine-t_rows))
        print("Query count", gvars.query_count)

        # And print how well we're doing
        check_quality(layer_num, extracted_normal, extracted_bias)

        # New generator
        critical_points = sweep_for_critical_points(1e1)

        # Solve for signs
        if layer_num == 0 and sizes[1] <= sizes[0]:
            extracted_sign = sign_recovery.solve_contractive_sign(known_T, extracted_normal, extracted_bias, layer_num)
        elif layer_num > 0 and sizes[1] <= sizes[0] and all(sizes[x+1] <= sizes[x]/2 for x in range(1,len(sizes)-1)):
            try:
                extracted_sign = sign_recovery.solve_contractive_sign(known_T, extracted_normal, extracted_bias, layer_num)
            except AcceptableFailure as e:
                print("Contractive solving failed; fall back to noncontractive method")
                if layer_num == len(A)-2:
                    print("Solve final two")
                    print("[STATS] layer %d: total %.1fs, queries in layer %d (cumulative %d)"
                          % (layer_num, time.time()-layer_t0,
                             gvars.query_count-layer_q0, gvars.query_count))
                    break

                extracted_sign, _ = sign_recovery.solve_layer_sign(known_T, extracted_normal, extracted_bias, critical_points,
                                                                   layer_num,
                                                                   l1_mask=np.int32(np.sign(mask)))
                
        else:
            if layer_num == len(A)-2:
                print("Solve final two")
                print("[STATS] layer %d: total %.1fs, queries in layer %d (cumulative %d)"
                      % (layer_num, time.time()-layer_t0,
                         gvars.query_count-layer_q0, gvars.query_count))
                break
            
            extracted_sign, _ = sign_recovery.solve_layer_sign(known_T, extracted_normal, extracted_bias, critical_points,
                                                               layer_num,
                                                               l1_mask=np.int32(np.sign(mask)))

        t_sign = time.time()
        print("[STATS] layer %d: sign recovery took %.1fs" % (layer_num, t_sign-t_refine))

        print("Extracted", extracted_sign)
        print('real sign', np.int32(np.sign(mask)))

        print("Total query count", gvars.query_count)

        # Correct signs
        extracted_normal *= extracted_sign
        extracted_bias *= extracted_sign
        extracted_bias = np.array(extracted_bias, dtype=np.float64)

        # Report how we're doing
        extracted_normal, extracted_bias = check_quality(layer_num, extracted_normal, extracted_bias, do_fix=True)

        extracted_normals.append(extracted_normal)
        extracted_biases.append(extracted_bias)

        print("[STATS] layer %d: total %.1fs, queries in layer %d (cumulative %d)"
              % (layer_num, time.time()-layer_t0,
                 gvars.query_count-layer_q0, gvars.query_count))
    
    known_T = KnownT(extracted_normals, extracted_biases)

    for a,b in sorted(query_count_at.items(),key=lambda x: -x[1]):
        print('count', b, '\t', 'line:', a, ':', self_lines[a-1].strip())

    # And then finish up
    t_final = time.time()
    if len(extracted_normals) == len(sizes)-2:
        print("Just solve final layer")
        ins, outs = collect_random_io()
        solve_final_layer(known_T, ins, outs)
    else:
        print("Solve final two")
        solve_final_two_layers(known_T, extracted_normal, extracted_bias)

    print("[STATS] final layer solve took %.1fs" % (time.time()-t_final))
    print("[STATS] total attack time: %.1fs" % (time.time()-attack_t0))
    print("[STATS] total queries on the true network: %d" % gvars.query_count)


def solve_final_two_layers(known_T, known_A0, known_B0):
    ## Recover the final two layers through brute forcing signs, then least squares
    ## Yes, this is mostly a copy of solve_layer_sign. I am repeating myself. Sorry.
    LAYER = len(sizes)-2

    filtered_inputs, filtered_outputs = collect_random_io()
    print('Total query count', gvars.query_count)
    print("Solving on", len(filtered_inputs))

    inputs, outputs = np.array(filtered_inputs), np.array(filtered_outputs)

    K = sizes[LAYER]
    print("K IS", K)
    shuf = list(range(1<<K))[::-1]

    # Brute-forcing 2^K sign assignments evaluates each candidate on the IO
    # set, so cost scales with the set size. A hundred random points are more
    # than enough to pin down the signs (this matches the old behavior of
    # sub-sampling the query cache down to ~100 points); the full 1e5 set is
    # only used for the final least-squares solve in solve_final_layer.
    BF_SIGN_SEARCH_POINTS = 100
    bf_inputs = inputs[:BF_SIGN_SEARCH_POINTS]
    bf_outputs = outputs[:BF_SIGN_SEARCH_POINTS]
    known_hidden_small = known_T.forward(bf_inputs, with_relu=True)
    print("Here before start", known_hidden_small.shape)

    start_time = time.time()

    extra_args_tup = (known_A0, known_B0, LAYER-1, known_hidden_small, K, -bf_outputs)
    def shufpp(s):
        for elem in s:
            yield elem, extra_args_tup

    # Brute force all sign assignments...
    all_res = pool[0].map(sign_recovery.is_solution, shufpp(shuf))

    end_time = time.time()

    scores = [r[0] for r in all_res]
    solution_attempts = sum([r[1] for r in all_res])
    total_attempts = len(all_res)

    print("Attempts at solution:", (solution_attempts), 'out of', total_attempts)
    print("Took", end_time-start_time, 'seconds')
    
    std = np.std([x[0] for x in scores])
    print('std',std)
    print('median', np.median([x[0] for x in scores]))
    print('min', np.min([x[0] for x in scores]))

    score, recovered_signs, final = min(scores,key=lambda x: x[0])
    print('recover', recovered_signs)

    known_A0 *= recovered_signs
    known_B0 *= recovered_signs

    out = known_T.extend_by(known_A0, known_B0)

    return solve_final_layer(out, inputs, outputs)

def solve_final_layer(known_T, inputs, outputs):
    if CHEATING:
        for i,(normal,bias) in enumerate(zip(known_T.A, known_T.B)):
            print()
            print("LAYER", i)
            check_quality(i, normal, bias)
    
    # The output layer is recovered from the FULL multi-output victim in a
    # single least-squares call: `outputs` carries all output dimensions as
    # multiple right-hand sides, so one factorization yields the complete
    # last weight matrix and bias (same one-solve pattern as the fully
    # end-to-end attack's last_hidden_layer_solve).
    outputs = run_full(inputs)
    hidden = known_T.forward(inputs, with_relu=True)

    hidden = np.concatenate([hidden, np.ones((hidden.shape[0], 1))], axis=1)

    solution = np.linalg.lstsq(hidden, outputs)

    vector = solution[0]

    At = known_T.A+[vector[:-1]]
    Bt = known_T.B+[vector[-1]]

    os.makedirs("tmp", exist_ok=True)
    print("SAVING", "tmp/extracted-%s_%s.p"%(seed,"-".join(map(str,sizes))))

    pickle.dump([At,
                 Bt],
                open("tmp/extracted-%s_%s.p"%(seed,"-".join(map(str,sizes))),"wb"))

    from src.global_vars import __cheat_A_full, __cheat_B_full
    pickle.dump([__cheat_A_full, __cheat_B_full],
                open("tmp/real-%s_%s.p"%(seed,"-".join(map(str,sizes))),"wb"))

    # Archive the recovered network in the release layout:
    # ../models/recovered_models/{seed}_{sizes}-param.pkl
    _rec_dir = os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir,
        "models", "recovered_models"))
    os.makedirs(_rec_dir, exist_ok=True)
    _rec_path = os.path.join(
        _rec_dir, "%s_%s-param.pkl" % (seed, "-".join(map(str, sizes))))
    print("SAVING", _rec_path)
    pickle.dump([At, Bt], open(_rec_path, "wb"))


    # MODIFIED (user-authorized counting fix, 2026-09-11): the verification
    # compares the extracted network against the victim oracle. Only the
    # victim side is a real query - the extracted side runs locally and is
    # NOT counted. Sample count reduced from 1e5 to 1e4.
    def extracted_forward(x):
        for i,(a,b) in enumerate(zip(At,Bt)):
            x = matmul(x,a,b)
            if i < len(sizes)-2:
                x = x*(x>0)
        return x

    def loss(x):
        return (extracted_forward(x)-run_full(x))
    ls = []
    for _ in range(1):
        print(_)
        inp = np.random.normal(0, 1, (10000, A[0].shape[0]))
        ls.extend(loss(inp).flatten())

    print("\n\n")

    print("Finally we are done.\n")
    
    print('Maximum logit loss on the unit sphere',np.max(np.abs(ls)))
    print('Median logit loss on the unit sphere',np.median(np.abs(ls)))
    print('Mean logit loss on the unit sphere',np.mean(np.abs(ls)))
    print("\nfin")

def set_timeout(time):
    def handler(a, b):
        print("Timed out.")
        print("I assume something bad happened. Did it?")
        exit(2)

    if not hasattr(signal, "SIGALRM"):
        # Windows has no SIGALRM; run without the alarm.
        print("WARNING: SIGALRM unavailable on this platform, timeout disabled.")
        return

    signal.signal(signal.SIGALRM, handler)

    # Set a 1 hour timelimit for experiments.
    signal.alarm(time)
    
        
if __name__ == "__main__":
    # We use mp.Pool to make some of our operations faster
    # Figure out how many threads we can use and create the pool now
    # Worker count can be capped via EXTRACT_POOL_WORKERS (parallelism only,
    # does not affect attack behavior or results).
    pool.append(mp.Pool(int(os.environ.get("EXTRACT_POOL_WORKERS", MPROC_THREADS//4))))

    set_timeout(60*60)

    print("START EXTRACTION ATTACK")
    # Make it so
    run_full_attack()
