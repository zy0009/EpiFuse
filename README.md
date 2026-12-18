# EpiFuse

Antibody-conditioned epitope prediction with relation-message routing and contact evidence aggregation.

[中文说明](README_zh.md) · [Data preparation](docs/DATA.md) · [Reproduction](docs/REPRODUCIBILITY.md)

EpiFuse encodes antigen and antibody residue graphs, exchanges information with bidirectional cross-attention, predicts residue-pair contact logits, refines contact evidence over antibody CDR neighborhoods, and aggregates the evidence into antigen epitope probabilities.

- Five dual-graph encoder blocks with EGNN messages over four intrachain relations.
- Residue-query / relation-message-key routing on the antigen side in blocks 2–5.
- Bidirectional decoder attention and two-direction residue-pair scoring.
- CDR-local contact refinement and learned-temperature, length-normalized LogSumExp pooling.
- 105-dimensional residue inputs; no protein-language-model embeddings required by the released configurations.

The default model uses structures taken from bound complexes. Its nine frame channels encode local basis directions in the original coordinate system; the model is not guaranteed to be invariant to arbitrary global rotation. See [the feature definition](docs/DATA.md).

## Installation

The reference environment is Linux, Python 3.10 and PyTorch 2.2.1 / CUDA 12.1. Install in a fresh environment:

```bash
conda create -n epifuse python=3.10 -y
conda activate epifuse
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.2.1+cu121.html
python -m pip install -r requirements.txt
```

For CPU-only checks, replace the PyTorch index by `https://download.pytorch.org/whl/cpu` and the scatter wheel page by `https://data.pyg.org/whl/torch-2.2.1+cpu.html`.

```bash
python train.py --split group --check
python tests/smoke.py
```

The smoke check uses synthetic graphs to verify forward prediction, batching, all documented model controls, gradient computation and exclusion of labels from model inputs. It does not evaluate biological accuracy. Exact installed package versions are recorded in [tested_environment.json](docs/tested_environment.json).

## Data

Datasets and trained weights are distributed separately and are not included in this repository. For AsEP, start with the [official dataset project](https://github.com/biochunan/AsEP-dataset) and [dataset record](https://zenodo.org/records/11495514). Preserve the dataset-owned surface/CDR selections, label mapping and split order.

Training consumes a torch-saved list of PyG `HeteroData` graphs and a separate split dictionary. Existing project datasets with a `.pkl` suffix are also accepted if they were saved with `torch.save`.

The PLM-free preparation entry point builds graphs from **already filtered** antigen-surface and antibody-CDR PDBs, plus aligned labels in a JSON manifest:

```bash
python prepare_data.py --manifest /path/to/manifest.json --output datasets/custom/graphs.pt
```

See [docs/DATA.md](docs/DATA.md) for the manifest, feature definition and alignment requirements. This entry point does not automatically reproduce the upstream surface selection, CDR numbering or label-to-residue mapping.

## Training

Use the prepared AsEP graph list and its corrected split file:

```bash
python train.py --split ratio --data /path/to/graphs.pt --splits /path/to/splits.pt --gpu 0 --seed 42
python train.py --split group --data /path/to/graphs.pt --splits /path/to/splits.pt --gpu 1 --seed 42
```

Each command runs in the foreground. It creates a unique run directory under `outputs/checkpoints/`, saves the launch configuration, trains for at most 130 epochs, selects by validation epitope AUPRC, calibrates node thresholds on validation data, and evaluates the test split.

To inspect settings without training:

```bash
python train.py --split group --dry-run
```

The saved SAbDab training configuration is included as `configs/sabdab.json`:

```bash
python train.py --split sabdab --data /path/to/sabdab_graphs.pt --splits /path/to/sabdab_splits.pt --gpu 0 --seed 999
```

It uses the original predefined split protocol and training-derived SAbDab loss weights. To use another custom configuration and a flat train/valid/test split:

```bash
python train.py --config /path/to/custom.json --predefined --data /path/to/graphs.pt --splits /path/to/splits.pt --gpu 0 --seed 999
```

Create the dataset-specific JSON from a composed configuration and supply its training-derived loss weights.

## Ablations

All controls share the same command-line entry point:

```bash
python train.py --split group --variant wo-routing --data /path/to/graphs.pt --splits /path/to/splits.pt --gpu 0 --seed 42
python train.py --split group --variant wo-consistency --data /path/to/graphs.pt --splits /path/to/splits.pt --gpu 0 --seed 42
python train.py --split group --variant wo-logsumexp --data /path/to/graphs.pt --splits /path/to/splits.pt --gpu 0 --seed 42
```

Additional controls: `wo-encoder-attention`, `wo-decoder-attention`, `wo-egnn`, `node-head`, and `antigen-only`. `--no-frame` zeros the last nine residue channels while preserving the 105D interface. `--interaction-only` disables node supervision and selects the checkpoint using validation contact AUPRC; its results belong to a separate contact-prediction task.

## Prediction

```bash
python predict.py --checkpoint /path/to/model_best.pt --data /path/to/graphs.pt --splits /path/to/splits.pt --split group --subset test --gpu 0 --contacts --output outputs/predictions
```

Omit `--splits` to predict every supplied graph. Labels are optional for prediction. Output files include residue-level probabilities, micro/macro ranking metrics when labels exist, and optional per-complex contact matrices. `interaction_matrix` contains **logits**; exported contact probabilities are obtained with sigmoid. Prediction does not recalibrate thresholds or use test labels to choose a model.

## Layout

```text
configs/              Composed AsEP-ratio, AsEP-group and SAbDab configurations
src/model/            EpiFuse, shared components, losses and metrics
src/data/             Feature builder, schema checks and split loading
train.py              Portable training and ablation entry point
prepare_data.py       PLM-free graph construction from aligned inputs
predict.py            Probability and contact-matrix export
tests/smoke.py        CPU software checks
docs/                 Data contract, settings and source provenance
```

Some historical component names contain `epiformer`. They are retained for checkpoint compatibility. Disabled surface-refinement modules remain in the inheritance tree and state dictionary; the released model does not execute the surface branch.

## Attribution and licensing

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSE.md](LICENSE.md) for code lineage and the current license status. Dataset and dependency licenses remain separate from this code release.
