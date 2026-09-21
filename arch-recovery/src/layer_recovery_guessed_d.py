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

import jax
import jax.numpy as jnp
import numpy as np
import time
import networkx as nx
import collections

from src.global_vars import *
from src.find_witnesses import do_better_sweep
from src.hyperplane_normal import get_ratios_lstsq

from src.utils import AcceptableFailure, GatherMoreData, matmul, KnownT, cheat_get_inner_layers, which_is_zero
import src.sign_recovery as sign_recovery


@jax.jit
def process_block(ratios, other_ratios):
    """
    Let jax efficiently compute pairwise similarity by blocking things.
    """
    differences = jnp.abs(ratios[:,jnp.newaxis,:] - other_ratios[jnp.newaxis,:,:])
    differences = differences / jnp.abs(ratios[:,jnp.newaxis,:]) + differences / jnp.abs(other_ratios[jnp.newaxis,:,:])

    close = differences < BLOCK_ERROR_TOL * jnp.log(ratios.shape[1])

    pairings = jnp.sum(close, axis=2) >= max(MIN_SAME_SIZE,BLOCK_MULTIPLY_FACTOR*(np.log(ratios.shape[1])-2))

    return pairings

def graph_solve(all_ratios, all_criticals, expected_neurons, LAYER, debug=False):
    # 1. Load the critical points and ratios we precomputed

    all_ratios = np.array(all_ratios, dtype=np.float64)
    all_ratios_f32 = np.array(all_ratios, dtype=np.float32)
    all_criticals = np.array(all_criticals, dtype=np.float64)

    # Batch them to be sensibly sized
    ratios_group = [all_ratios_f32[i:i+1000] for i in range(0,len(all_ratios),1000)]
    criticals_group = [all_criticals[i:i+1000] for i in range(0,len(all_criticals),1000)]
                    
    # 2. Compute the similarity pairwise between the ratios we've computed

    print("Go up to", len(criticals_group))
    now = time.time()
    all_pairings = [[] for _ in range(sum(map(len,ratios_group)))]
    for batch_index,(criticals,ratios) in enumerate(zip(criticals_group, ratios_group)):
        print(batch_index)

        # Compute the all-pairs similarity
        axis = list(range(all_ratios.shape[1]))
        random.shuffle(axis)
        axis = axis[:20]
        for dim in axis:
            # We may have an error on one of the directions, so let's try all of them
            scaled_all_ratios =  all_ratios_f32 / all_ratios_f32[:,dim:dim+1]
            scaled_ratios = ratios / ratios[:,dim:dim+1]

            batch_pairings = process_block(scaled_ratios, scaled_all_ratios)
            
            # To get the offset, Compute the cumsum of the length up to batch_index
            batch_offset = sum(map(len,ratios_group[:batch_index]))
            # And now create the graph matching ratios that are similar
            for this_batch_i,global_j in zip(*np.nonzero(np.array(batch_pairings))):
                all_pairings[this_batch_i + batch_offset].append(global_j)
    print(time.time()-now)

    graph = nx.Graph()
    # Add the edges to the graph, removing self-loops
    graph.add_edges_from([(i,j) for i,js in enumerate(all_pairings) for j in js if abs(i-j) > 1]) 
    components = list(nx.connected_components(graph))

    sorted_components = sorted(components, key=lambda x: -len(x))

    if CHEATING:
        print('Total (unmatched) examples found:', sorted(collections.Counter(which_is_zero(LAYER, cheat_get_inner_layers(all_criticals))).items()))

        #for crit,rat in zip(all_criticals,all_ratios):
        #    if which_is_zero(LAYER, cheat_get_inner_layers(crit)) == 6:
        #        print(" ".join("%.6f"%abs(x) if not np.isnan(x) else "     nan" for x in rat))
            
        #cc = which_is_zero(LAYER, cheat_get_inner_layers(all_criticals))
        #print("THREES")
        #
        #threes = []
        #print("Pair", process_block
        #      [all_ratios[x] for x in range(len(all_criticals)) if cc[x] == 3]

            

    if len(components) == 0:
        print("No components found")
        raise AcceptableFailure()
    print("Graph search found", len(components), "different components with the following counts", list(map(len,sorted_components)))

    if CHEATING:
        which_neurons = [collections.Counter(which_is_zero(LAYER, cheat_get_inner_layers(all_criticals[list(orig_component)]))) for orig_component in sorted_components]
        first_index_of = [-1]*expected_neurons

        for i,items in enumerate(which_neurons):
            for item in items.keys():
                if first_index_of[item] == -1:
                    first_index_of[item] = i

        print('These components corresopnd to', which_neurons)
        print("Withe the corresponding index in the list:", first_index_of)

    previous_num_components = np.inf
    
    while previous_num_components > len(sorted_components):
        previous_num_components = len(sorted_components)
        candidate_rows = []
        candidate_components = []

        datas = [all_ratios[list(component)] for component in sorted_components]
        results = pool[0].map(ratio_normalize, datas)

        candidate_rows = [x[0] for x in results]
        candidate_components = sorted_components

        candidate_rows = np.array(candidate_rows)

        new_pairings = [[] for _ in range(len(candidate_rows))]
        
        # Re-do the pairings
        for dim in range(all_ratios.shape[1]):
            scaled_ratios = candidate_rows / candidate_rows[:,dim:dim+1]

            batch_pairings = process_block(scaled_ratios, scaled_ratios)
            
            # And now create the graph matching ratios that are similar
            for this_batch_i,global_j in zip(*np.nonzero(np.array(batch_pairings))):
                new_pairings[this_batch_i].append(global_j)
            
        graph = nx.Graph()
        # Add the edges to the graph, ALLOWING self-loops this time
        graph.add_edges_from([(i,j) for i,js in enumerate(new_pairings) for j in js]) 
        components = list(nx.connected_components(graph))

        components = [sum([list(candidate_components[y]) for y in comp],[]) for comp in components]

        sorted_components = sorted(components, key=lambda x: -len(x))

        print("After re-doing the graph, the component counts is", len(components), "with items", list(map(len,sorted_components)))

        if CHEATING:
            which_neurons = [collections.Counter(which_is_zero(LAYER, cheat_get_inner_layers(all_criticals[list(orig_component)]))) for orig_component in sorted_components]
            first_index_of = [-1]*expected_neurons
        
            for i,items in enumerate(which_neurons):
                for item in items.keys():
                    if first_index_of[item] == -1:
                        first_index_of[item] = i
            
            print('Corresponding to', which_neurons)
            print("First index:", first_index_of)
        
            print("Expected neurons", expected_neurons)


    print("Processing each connected component in turn.")
            
    resulting_examples = []
    resulting_rows = []

    skips_because_of_nan = 0
    failure = None
    
    for c_count, component in enumerate(sorted_components):
        if debug:
            print("\n")
            if c_count >= expected_neurons:
                print("WARNING: This one might be a duplicate!")
        print("On component", c_count, "with indexs", component)
        if debug and CHEATING:
            inner = cheat_get_inner_layers(all_criticals[list(component)])
            print('Corresponding to (cheating) ', which_is_zero(LAYER, inner))

        possible_matrix_rows = all_ratios[list(component)]
        
        guessed_row, normalize_axis, normalize_error = ratio_normalize(possible_matrix_rows)

        print('The guessed error in the computation is',normalize_error, 'with', len(component), 'witnesses')
        if normalize_error > .01 and len(component) <= 5:
            print("Component size less than 5 with high error; this isn't enough to be sure")
            continue
        
        print("Normalize on axis", normalize_axis)

        if len(resulting_rows):
            scaled_resulting_rows = np.array(resulting_rows)
            #print(scaled_resulting_rows.shape)
            scaled_resulting_rows /= scaled_resulting_rows[:,normalize_axis:normalize_axis+1]
            delta = np.abs(scaled_resulting_rows - guessed_row[np.newaxis,:])
            if min(np.nanmax(delta, axis=1)) < 1e-2:
                print("Likely have found this node before")
                raise


        if CHEATING:
            # Check our work against the ground truth entries in the corresponding matrix
            layers = cheat_get_inner_layers(all_criticals[list(component)[0]])
            layer_vals = [np.min(np.abs(x)) for x in layers]
            which_layer = np.argmin(layer_vals)
        
            M = A[which_layer]
            which_neuron = which_is_zero(which_layer, layers)
            print("Neuron corresponds to", which_neuron)
            if which_layer != LAYER:
                which_neuron = 0
                normalize_axis = 0

            actual_row = M[:,which_neuron]/M[normalize_axis,which_neuron]
            actual_row = actual_row[:guessed_row.shape[0]]
    
            do_print_err = np.any(np.isnan(guessed_row))
    
            if which_layer == LAYER:
                error = np.max(np.abs(np.abs(guessed_row)-np.abs(actual_row)))
            else:
                error = 1e6
            print('max error', "%0.8f"%error, len(component))
            if (error > 1e-4 * len(guessed_row) and debug) or do_print_err:
                print('real ', " ".join("%2.3f"%x for x in actual_row))
                print('guess', " ".join("%2.3f"%x for x in guessed_row))
                print('gap', " ".join("%2.3f"%(np.abs(x-y)) for x,y in zip(guessed_row,actual_row)))
                #print("scale", scale)
                print("--")
                for row in possible_matrix_rows:
                    print('posbl', " ".join("%2.3f"%x for x in row/row[normalize_axis]))
                print("--")
                
                scale = 10**int(np.round(np.log(np.nanmedian(np.abs(possible_matrix_rows)))/np.log(10)))
                possible_matrix_rows /= scale
                for row in possible_matrix_rows:
                    print('posbl', " ".join("%2.3f"%x for x in row))
        if np.any(np.isnan(guessed_row)) and c_count < expected_neurons:
            print("Got NaN, need more data",len(component)/sum(map(len,components)),1/sizes[LAYER+1])
            if len(component) >= 3:
                if c_count < expected_neurons:
                    failure = GatherMoreData([all_criticals[x] for x in component])
                skips_because_of_nan += 1
            continue

        guessed_row[np.isnan(guessed_row)] = 0

        if c_count < expected_neurons and len(component) >= 3:
            resulting_rows.append(guessed_row)
            resulting_examples.append([all_criticals[x] for x in component])
        else:
            print("Don't add it to the set")


    # We set failure when something went wrong but we want to defer crashing
    # (so that we can use the partial solution)

    if len(resulting_rows)+skips_because_of_nan < expected_neurons and len(all_ratios) < DEAD_NEURON_THRESHOLD:
        print("We have not explored all neurons. Do more random search", len(resulting_rows), skips_because_of_nan, expected_neurons)
        raise AcceptableFailure(partial_solution=(np.array(resulting_rows), resulting_examples))
    else:
        print("At this point, we just assume the neuron must be dead")
        while len(resulting_rows) < expected_neurons:
            resulting_rows.append(np.zeros_like((resulting_rows[0])))
            resulting_examples.append([np.zeros_like(resulting_examples[0][0])])

    # Here we know it's a GatherMoreData failure, but we want to only do this
    # if there was enough data for everything else
    if failure is not None:
        print("Need to raise a previously generated failure.")
        raise failure


    print("Successfully returning a solution attempt.\n")
    return resulting_examples, resulting_rows

def graph_clustering(all_ratios, all_criticals):
    # 1. Load the critical points and ratios we precomputed

    all_ratios = np.array(all_ratios, dtype=np.float64)
    all_ratios_f32 = np.array(all_ratios, dtype=np.float32)
    all_criticals = np.array(all_criticals, dtype=np.float64)

    # Batch them to be sensibly sized
    ratios_group = [all_ratios_f32[i:i+1000] for i in range(0,len(all_ratios),1000)]
    criticals_group = [all_criticals[i:i+1000] for i in range(0,len(all_criticals),1000)]
                    
    # 2. Compute the similarity pairwise between the ratios we've computed
    all_pairings = [[] for _ in range(sum(map(len,ratios_group)))]
    for batch_index,(criticals,ratios) in enumerate(zip(criticals_group, ratios_group)):
        # print(batch_index)

        # Compute the all-pairs similarity
        axis = list(range(all_ratios.shape[1]))
        random.shuffle(axis)
        axis = axis[:20]
        for dim in axis:
            # We may have an error on one of the directions, so let's try all of them
            scaled_all_ratios =  all_ratios_f32 / all_ratios_f32[:,dim:dim+1]
            scaled_ratios = ratios / ratios[:,dim:dim+1]

            batch_pairings = process_block(scaled_ratios, scaled_all_ratios)
            
            # To get the offset, Compute the cumsum of the length up to batch_index
            batch_offset = sum(map(len,ratios_group[:batch_index]))
            # And now create the graph matching ratios that are similar
            for this_batch_i,global_j in zip(*np.nonzero(np.array(batch_pairings))):
                all_pairings[this_batch_i + batch_offset].append(global_j)

    graph = nx.Graph()
    # Add the edges to the graph, removing self-loops
    graph.add_edges_from([(i,j) for i,js in enumerate(all_pairings) for j in js if abs(i-j) > 1]) 
    components = list(nx.connected_components(graph))

    sorted_components = sorted(components, key=lambda x: -len(x))

    if len(components) == 0:
        print("No components found")
        raise AcceptableFailure()
    print("Graph search found", len(components), "different components with the following counts", list(map(len,sorted_components)))

    previous_num_components = np.inf
    
    while previous_num_components > len(sorted_components):
        previous_num_components = len(sorted_components)
        candidate_rows = []
        candidate_components = []

        datas = [all_ratios[list(component)] for component in sorted_components]
        results = pool[0].map(ratio_normalize, datas)

        candidate_rows = [x[0] for x in results]
        candidate_components = sorted_components

        candidate_rows = np.array(candidate_rows)

        new_pairings = [[] for _ in range(len(candidate_rows))]
        
        # Re-do the pairings
        for dim in range(all_ratios.shape[1]):
            scaled_ratios = candidate_rows / candidate_rows[:,dim:dim+1]

            batch_pairings = process_block(scaled_ratios, scaled_ratios)
            
            # And now create the graph matching ratios that are similar
            for this_batch_i,global_j in zip(*np.nonzero(np.array(batch_pairings))):
                new_pairings[this_batch_i].append(global_j)
            
        graph = nx.Graph()
        # Add the edges to the graph, ALLOWING self-loops this time
        graph.add_edges_from([(i,j) for i,js in enumerate(new_pairings) for j in js]) 
        components = list(nx.connected_components(graph))

        components = [sum([list(candidate_components[y]) for y in comp],[]) for comp in components]

        sorted_components = sorted(components, key=lambda x: -len(x))

        print("After re-doing the graph, the component counts is", len(components), "with items", list(map(len,sorted_components)))
    
    return sorted_components

def ratio_normalize(possible_matrix_rows):
    # We get a set of a bunch of numbers
    # a1 b1 c1 d1 e1 f1 g1 
    # a2 b2 c2 d2 e2 f2 g2
    # such that some of them are nan
    # We want to compute the pairwise ratios ignoring the nans

    now = time.time()
    rows = np.asarray(possible_matrix_rows)

    # Vectorized pairwise ratios: (n, d, d) instead of a d×d nest of Python lists.
    # Critical for large d (e.g. MNIST 784): the old list path alone was hundreds of MB/worker.
    dtype = np.float32 if rows.shape[1] > 100 else np.float64
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_stack = (rows[:, :, np.newaxis] / rows[:, np.newaxis, :]).astype(dtype, copy=False)

    medians = np.nanmedian(ratio_stack, axis=0)
    errors = np.nanstd(ratio_stack, axis=0) / np.sum(~np.isnan(ratio_stack), axis=0)**.5
    errors += 1e-2 * (np.sum(~np.isnan(ratio_stack), axis=0) == 1)
    errors /= np.abs(medians)
    errors[np.isnan(errors)] = 1e6
    del ratio_stack

    ratio_evidence = medians

    last_nan_count = 1e8
    last_total_cost = 1e8

    # Choose the column with the fewest nans to return
    nancount = np.sum(np.isnan(ratio_evidence), axis=0)

    #print("Column nan count", nancount)
    
    column_ok = np.min(nancount) == nancount

    best = (None, np.inf)

    # Quality of column j is Σ_{i,k} |R[i,j]*R[j,k] - R[i,k]|.
    # Evaluate per column with an (d, d) temporary — never materialize the (d, d, d)
    # broadcast product (≈1.9GB at d=784; × pool workers → cgroup OOM).
    for column in range(len(column_ok)):
        if not column_ok[column]:
            continue

        predicted = (ratio_evidence[:, column:column+1]
                     * ratio_evidence[column:column+1, :])
        quality = np.nansum(np.abs(predicted - ratio_evidence))
        #print('q',quality)
        if quality < best[1]:
            best = (column, quality)

    column, best_error = best
    
    return ratio_evidence[:,column], column, best_error

def gather_ratios(critical_points, known_T, LAYER, COUNT):
    lack_of_rank_sum = 0
    this_layer_critical_points = []
    for point in critical_points:
        if LAYER > 0:
            # Filter out critical points that belong to previous layers
            if any(np.any(np.abs(x) < 1e-5) for x in known_T.get_hidden_layers(point)):
                continue

        for EPS in [GRAD_EPS, GRAD_EPS/10, GRAD_EPS/100]:
            try:
                normal, lack_of_rank = get_ratios_lstsq(LAYER, [point], [range(DIM)], known_T, eps=EPS)
                normal = normal[0].flatten()
                lack_of_rank = lack_of_rank[0]
                if lack_of_rank:
                    lack_of_rank_sum += 1
                    if not IGNORE_LACK_OF_RANK:
                        break
                this_layer_critical_points.append((normal, point))
                break
            except AcceptableFailure:
                # print("Try again with smaller eps")
                pass

        if len(this_layer_critical_points) >= COUNT:
            break

    return this_layer_critical_points, lack_of_rank_sum

def observe_clustering_distribution(critical_points, known_T, layer, count, global_known_T: KnownT, critical_pool: list[np.ndarray]):
    def inherited_critical_point():
        # First generate critical point from inherited data
        for point in critical_pool:
            yield point
        # Then generate new critical point
        for point in critical_points:
            yield point

    try:
        this_layer_critical_points, lack_of_rank_sum = gather_ratios(inherited_critical_point(), known_T, layer, count)
    except Exception as e:
        print(f"Error occurred while gathering critical points: {e}")
        return None
    print(f"Totally gathered {len(this_layer_critical_points)} critical points")
    
    ## filter out duplicates
    filtered_points = []

    # Let's not add points that are identical to onees we've already done.
    for i,(ratio1,point1) in enumerate(this_layer_critical_points):
        for ratio2,point2 in this_layer_critical_points[i+1:]:
            if np.sum((point1 - point2)**2)**.5 < 1e-10:
                break
        else:
            filtered_points.append((ratio1, point1))
    
    this_layer_critical_points = filtered_points
    only_points = [x[1] for x in this_layer_critical_points]
    print(f"After filtering duplicates we're down to {len(this_layer_critical_points)} critical points")

    # Show information: see which layers these critical points belong to
    layer_show_num = dict()
    for point in only_points:
        layer_pos = global_known_T.get_critical_position(point)[0]
        layer_show_num[layer_pos] = layer_show_num.get(layer_pos, 0) + 1
    print(f"Critical points distribution by layer: {layer_show_num}")

    # Execute graph clustering
    print("Start trying to do the graph clustering")
    try:
        critical_clusters = graph_clustering([x[0] for x in this_layer_critical_points], [x[1] for x in this_layer_critical_points])
    except AcceptableFailure:
        critical_clusters = []
    cluster_sum = sum(len(cluster) for cluster in critical_clusters)
    print(f"Get {len(critical_clusters)} clusters")
    print(f"Total critical points in clusters: {cluster_sum}")
    total_tried_num = count if IGNORE_LACK_OF_RANK else count + lack_of_rank_sum
    print(f"Lack of rank ratio: {lack_of_rank_sum}/{total_tried_num}={lack_of_rank_sum/total_tried_num}")
    return [[global_known_T.get_critical_position(this_layer_critical_points[x][1]) for x in cluster]for cluster in critical_clusters], cluster_sum, only_points