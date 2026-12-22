#!/usr/bin/env python3
"""OPTICS clustering module (scikit-learn-backed) for omnibenchmark.

Same structure and entry points as the scanpy Leiden clustering module
(parse_args / load input / cluster / main, writing one clusters.tsv), but
OPTICS is a different kind of algorithm and that changes what it needs as
input:

Leiden runs on a graph — it needs a *precomputed* neighbor graph
({name}_neighbors.h5 from the knn entrypoint), because "neighbors" for
graph community detection is exactly that graph.

OPTICS is a density-based algorithm — it builds its reachability ordering
by repeatedly asking "who is near this point?" over raw coordinates, and
answering that question fast (via a ball tree / kd-tree) is the whole
point of the --algorithm knob below. This module reads the embedding directly
({name}_embedding.tsv from any embedding-producing stage, before the knn step)
instead of the neighbors bundle, and lets scikit-learn build its own neighbor
search using whichever algorithm is selected.

Output:
  clusters_embedding_tsv — cell_id<TAB>cluster, written to the path given as
  --output clusters_embedding_tsv=PATH (omnibenchmark api 0.8)

Density-based clustering can leave points unassigned: cluster "-1" means
noise/outlier, a point that never became a core point or fell in the
reachability neighborhood of one. Leiden never does this — every cell
ends up in some community — so "-1" rows are new behavior to expect
downstream.

Nearest-neighbor search backend (--algorithm)
----------------------------------------------
OPTICS needs a lot of "who is near me" queries while building its
reachability ordering; --algorithm picks how those queries are answered:

  auto       let scikit-learn choose based on data shape/dimensionality
  ball_tree  hierarchical ball partitioning; keeps working well as the
             number of PCA dimensions grows
  kd_tree    axis-aligned space partitioning; fastest in low dimensions
             (roughly <20) but degrades as dimensionality grows
  brute      brute-force pairwise distances; slowest, but always correct
             and the only option for exotic/non-metric distances the
             tree structures can't index

Cluster extraction (--flavor)
-----------------------------
OPTICS itself only produces a reachability ordering; one of two methods
turns that ordering into actual cluster labels. --flavor names the method,
in the same namespace as the other CLUST_E modules (kmeans, hdbscan, dbscan),
and maps to scikit-learn's cluster_method:

  optics_xi  (cluster_method="xi") cuts the ordering at steep drops in
             reachability distance, governed by --xi; handles clusters of
             varying density, which is the main reason to pick OPTICS over
             DBSCAN

Only optics_xi is offered. scikit-learn's other method, dbscan, cuts at a flat eps
that would need its own required param (and max_eps with it); neither is in
the plan, so both were dropped with the api 0.8 port (params have no
defaults). max_eps is left at scikit-learn's inf (consider all points).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import polars as pl
from obkit import cli
from sklearn.cluster import OPTICS

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local readers
from readers import read_embedding  # noqa: E402

log = logging.getLogger(__name__)

# --flavor -> scikit-learn OPTICS cluster_method
FLAVOR_CLUSTER_METHOD = {"optics_xi": "xi"}


def parse_args():
    # Inputs from the CLUST_E stage schema (--embedding_tsv). Params have no
    # defaults: the plan passes all of them.
    #   min_samples     points needed in a neighborhood for a core point (DBSCAN's
    #                   min_pts); higher = fewer, denser clusters
    #   algorithm       nearest-neighbor search backend, see module docstring
    #   metric          distance for the neighbor search, e.g. euclidean, manhattan,
    #                   cosine (cosine needs algorithm=brute)
    #   flavor          how to cut the reachability ordering; only optics_xi
    #                   (scikit-learn cluster_method="xi"), see docstring
    #   xi              steepness threshold for xi extraction
    #   random_seed     interface parity with the other clustering entrypoints;
    #                   OPTICS has no random component, so it is accepted but unused
    return (
        cli.schema("src/common/schema/CLUST_E.json")
        .params(
            min_samples=int,
            algorithm=cli.param(str, choices=["ball_tree", "kd_tree", "brute"]),
            metric=str,
            flavor=cli.param(str, choices=list(FLAVOR_CLUSTER_METHOD)),
            xi=float,
            random_seed=int,
        )
        .outputs("clusters_embedding_tsv")
        .parse()
    )


def cluster_optics(matrix, min_samples, algorithm, metric, cluster_method, xi):
    """Run scikit-learn's OPTICS over a dense (n_cells, n_pcs) embedding matrix.

    Returns cluster labels as strings, one per row of `matrix`, in the same
    order; "-1" marks noise points that OPTICS did not assign to any cluster.
    """
    model = OPTICS(
        min_samples=min_samples,
        algorithm=algorithm,
        metric=metric,
        cluster_method=cluster_method,
        xi=xi,
    )
    labels = model.fit_predict(matrix)
    return [str(label) for label in labels]


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    print(f"Full command: {' '.join(sys.argv)}")
    args = parse_args()
    for k, v in vars(args).items():
        if k != "outputs":
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    matrix, cell_ids = read_embedding(args.embedding_tsv)
    labels = cluster_optics(
        matrix, args.min_samples, args.algorithm, args.metric,
        FLAVOR_CLUSTER_METHOD[args.flavor], args.xi,
    )

    out = args.outputs["clusters_embedding_tsv"]
    pl.DataFrame({"cell_id": cell_ids, "cluster": labels}).write_csv(out, separator="\t")
    print(f"  wrote: {out}")


if __name__ == "__main__":
    main()
