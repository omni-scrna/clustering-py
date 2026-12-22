# Clustering Py

Python clustering methods that do not strictly fit into scanpy. Currently
implements OPTICS (scikit-learn) on an embedding, for the CLUST_E stage.

## Usage

Arguments are parsed with [obkit](https://github.com/omnibenchmark/obkit),
omnibenchmark api 0.8.0. Run from the module root; inputs come from the CLUST_E
stage schema (`src/common/schema/CLUST_E.json`), the output path from
`--output clusters_embedding_tsv=PATH`, and every param is required.

```bash
python clustering_OPTICS.py \
  --embedding_tsv path/to/pc_scrapper_embedding.tsv \
  --min_samples 10 \
  --algorithm ball_tree \
  --metric euclidean \
  --flavor optics_xi \
  --xi 0.05 \
  --random_seed 42 \
  --output clusters_embedding_tsv=out/cluster_optics_clusters.tsv
```

## Output

`clusters_embedding_tsv`: `cell_id<TAB>cluster`, one row per cell. Cluster
`-1` marks noise points OPTICS did not assign to any cluster.

## Entrypoints

| Entrypoint | Script               | Method |
|------------|----------------------|--------|
| `cluster`  | clustering_OPTICS.py | OPTICS |

## Parameters

No defaults; the plan passes all of them (`cluster_optics`).

| Parameter        | Description | Plan values |
|------------------|-------------|-------------|
| `min_samples`    | points in a neighborhood for a core point | 10, 30, 50 |
| `algorithm`      | neighbor search: `ball_tree`, `kd_tree`, `brute` | all three (brute only for cosine) |
| `metric`         | distance for the neighbor search | euclidean, manhattan, cosine |
| `flavor`         | reachability cut; only `optics_xi` (scikit-learn `cluster_method="xi"`) | optics_xi |
| `xi`             | steepness threshold for xi | 0.05 |
| `random_seed`    | accepted for parity, unused (OPTICS is deterministic) | 42 |

## Citation

If you use this module in your research, please cite it using the information in `CITATION.cff`.
