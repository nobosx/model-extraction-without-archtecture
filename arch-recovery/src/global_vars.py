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
import multiprocessing as mp
import numpy as np
import random
import pickle
import os

#####################################################################
## GLOBAL VARIABLES. I am a bad person and use globals. I'm sorry. ##
#####################################################################

from jax import config
config.update("jax_enable_x64", True)

# To ensure reproducible results to help debugging, set seeds for randomness.
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42 # for luck
np.random.seed(seed)
random.seed(seed)

# sizes is the number of relus in each layer
sizes = list(map(int,sys.argv[1].split("-")))
dimensions = [tuple([x]) for x in sizes]
neuron_count = sizes

DIM = sizes[0]

# Victim models live in the shared models/ directory at the repository root
# (one level above this arch-recovery/ directory).
_MODELS_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "models"))
with open(os.path.join(
        _MODELS_DIR, "%s_%s.pkl" % (seed, "-".join(map(str, sizes)))), "rb") as f:
    loaded_data = pickle.load(f)
__cheat_A, __cheat_B = loaded_data[0], loaded_data[1]

# In order to help debugging, we're going to log what lines of code
# cause lots of queries to be generated. Use this to improve things.
query_count = 0
query_count_at = {}

# HYPERPARAMETERS. Change these at your own risk. It may all die.

import os
PARAM_SEARCH_AT_LOCATION = float(os.environ.get("PARAM_SEARCH_AT_LOCATION", "100"))
GRAD_EPS = 1e-4
SKIP_LINEAR_TOL = 1e-8
BLOCK_ERROR_TOL = 1e-3
BLOCK_MULTIPLY_FACTOR = 2
DEAD_NEURON_THRESHOLD = 1000
MIN_SAME_SIZE = 4 # this is most likely what should be changed

if len(sizes) == 3:
    PARAM_SEARCH_AT_LOCATION = float(os.environ.get("PARAM_SEARCH_AT_LOCATION", "10000"))
    GRAD_EPS = 1e1
    SKIP_LINEAR_TOL = 1e-7
    BLOCK_MULTIPLY_FACTOR = 8

# When we save the results, we're going to use this to make sure that
# (a) we don't trash over old results, but
# (b) we don't keep stale results around
name_hash = "-".join(map(str,sizes))+str(hash(tuple(np.random.get_state()[1])))

# CHEAT MODE. Turning on lets you read the actual weight matrix.

# Enable IDDQD mode
# In order to debug sometimes it helps to be able to look at the actual values of the
# true weight matrix.
# When we're allowed to do that, assign them from __cheat_A and __cheat_B
# When we're not, then just give them a constant 0 so the code doesn't crash
CHEATING = False
    
if CHEATING:
    A = [np.array(x) for x in __cheat_A]
    B = [np.array(x) for x in __cheat_B]
else:
    A = [np.zeros_like(x) for x in __cheat_A]
    B = [np.zeros_like(x) for x in __cheat_B]

# Windows WaitForMultipleObjects supports at most 63 handles, so pools with
# more than ~60 workers crash on high-core-count machines.
MPROC_THREADS = min(max(mp.cpu_count(),1),60)
pool = []

# Keep lack-of-rank ratio points instead of dropping them (noisier ratios, but
# deep-layer neurons whose critical points are always rank-deficient otherwise
# become invisible to clustering). Override via env var.
import os
IGNORE_LACK_OF_RANK = os.environ.get("IGNORE_LACK_OF_RANK", "0") == "1"