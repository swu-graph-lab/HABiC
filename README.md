# HABiC

Implementation of **HABiC: Higher-Order Structure-Attribute Propagation for Deep Attributed Bipartite Graph Clustering**.

Longlong Lin, Haiqi Deng, Jin Zhao, and Zeli Wang · **AAAI 2027, accepted**.
[Publication record](https://longlonglin.github.io/publications/#2027) · [SWU Graph Lab](https://swu-graph-lab.github.io/)

![Framework of HABiC](framework.png)

## Setup

The supplied environment uses Python 3.10 and the pinned dependencies in
`requirements.txt`.

```bash
git clone https://github.com/swu-graph-lab/HABiC.git
cd HABiC
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS, or
`.venv\Scripts\Activate.ps1` in Windows PowerShell, then install:

```bash
python -m pip install -r requirements.txt
```

CUDA is selected automatically when available. Use `--device cpu` for CPU
execution, or `--device cuda` for GPU execution.

## Run

Train and evaluate Cora using its saved configuration:

```bash
python main.py --config configs/cora.yaml --data-root ./datasets --seed 0
```

Run all six datasets from the repository root on Linux/macOS or in Bash:

```bash
bash scripts/run_all.sh ./datasets 0
```

The last argument is the training seed. On Windows, run `python main.py`
with the appropriate configuration file from the table below.

| Dataset | Configuration |
| --- | --- |
| CiteSeer | `configs/citeseer.yaml` |
| Cora | `configs/cora.yaml` |
| Flickr | `configs/flickr.yaml` |
| BlogCatalog | `configs/blogcatalog.yaml` |
| CLASSIC4 | `configs/classic4.yaml` |
| REVIEWS | `configs/reviews.yaml` |

All six datasets are included in `datasets/`. Each contains `Attribute_U.npz`,
`Edge.txt`, and `Label_U.txt`.

For a short installation check:

```bash
python main.py --config configs/cora.yaml --data-root ./datasets --epochs 1 --seed 0
```

This checks the training and evaluation path; it is not a benchmark run.

## Configuration and outputs

Command-line arguments override YAML settings, which override code defaults.
Use `python main.py --help` to list the options.

Each invocation trains from scratch and evaluates the final epoch. Predicted
labels are written under `outputs/<dataset>/` and `outputs/labels/`; metrics
and effective settings are saved to `outputs/metrics/` as JSON. Change the
output directory with `--save-root`, and distinguish repeated runs with
`--run-id` and `--seed`, for example:

```bash
python main.py --config configs/cora.yaml --seed 1 --run-id 2 --save-root outputs/seed1
```

The supplied implementation reports ACC, purity, ARI, macro/micro F1, and a
field named `NMI`. **That `NMI` field calls `adjusted_mutual_info_score` in
`eval.py`, so its value is AMI, not normalized mutual information.** This
release preserves the supplied metric calculation and output field names.

The default number of clusters is inferred from `Label_U.txt`; it can be set
explicitly with `--num-clusters`. Labels are also used for evaluation. The
training objective combines cut, orthogonality, and reconstruction losses.
One invocation uses one seed; aggregate multiple runs separately when reporting
multi-seed results.

## Files

| File or directory | Purpose |
| --- | --- |
| `main.py` | Entry point used by the commands above |
| `candidate_graph.py` | Candidate graph construction |
| `eval.py` | Metrics and output helpers |
| `train.py` | Additional training script from the supplied package |
| `configs/` | Fixed dataset configurations |
| `scripts/` | Single-dataset and all-dataset launch scripts |
| `datasets/` | Included features, edges, and labels |
