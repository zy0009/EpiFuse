# Configuration and reproduction

`configs/ratio.json` and `configs/group.json` contain the composed training configurations of the currently adopted AsEP models. They preserve scientific hyperparameters while replacing machine-specific data, tracking and output paths. The ratio/group selectors refer to the dataset split, not to different prediction targets.

`configs/sabdab.json` is exported from a saved SAbDab EpiFuse checkpoint and retains its dataset-specific loss weights and predefined split selection. `--split sabdab` loads this configuration directly. Its preprocessing and graph order must match the associated SAbDab split file.

## Main settings

| Setting | AsEP-ratio | AsEP-group |
| --- | ---: | ---: |
| Encoder blocks | 5 | 5 |
| Hidden width | 128 | 128 |
| Encoder attention heads | 8 | 8 |
| Decoder attention layers | 2 | 3 |
| Batch size | 8 | 8 |
| Maximum epochs | 130 | 130 |
| Learning rate | 0.00009095 | 0.00011710723559620578 |
| Weight decay | 0.00001179 | 0.00001721182136743207 |
| Encoder dropout | See config | 0.05 |
| Decoder dropout | See config | 0.15 |
| Epitope BCE positive weight | See config | 30 |
| Early stopping patience | 10 | 10 |
| ReduceLROnPlateau patience | 5 | 5 |

Early stopping monitors validation epitope AUPRC. The learning-rate scheduler separately monitors validation loss and reduces the learning rate after a plateau. Node classification thresholds are selected by MCC on validation predictions and frozen for test evaluation. The contact threshold defaults to the configured value, 0.3. See the saved threshold JSONs in each run's `summary/` directory.

The launcher sets `EPIFORMER_CONTROLLED_FOLD_INIT=true`, matching the adopted controlled initialization. It seeds initialization at the actual fold-model construction site. Repeated runs with the same seed are repeats; independent-seed experiments require distinct seed values. Dataset splitting remains fixed when changing initialization seed for a predefined split.

The active encoder configuration is `model.epiformer`; older `ag_encoder` / `ab_encoder` fields remain for shared-component compatibility and do not determine the five-block depth of the released model.

## Controls

| CLI variant | Change |
| --- | --- |
| `wo-routing` | Four relation message sums without the learned relation routing |
| `wo-consistency` | Disable contact evidence refinement |
| `wo-logsumexp` | Replace learned LogSumExp by max pooling |
| `wo-encoder-attention` | Disable encoder cross-chain attention updates |
| `wo-decoder-attention` | Replace decoder cross-chain attention updates by zero updates |
| `wo-egnn` | Remove intrachain EGNN updates on both sides |
| `node-head` | Direct residue heads replace pair prediction; pair and auxiliary distance losses disabled |
| `antigen-only` | Antigen encoder and node head; no antibody or pair modules used |

The entry point applies each control to the selected base configuration. Historical ablations may have used earlier base configurations; use the configuration saved with an individual experiment when reproducing that experiment exactly.

`--no-frame` is a separate controlled feature ablation: channels 96–104 are zeroed in both training and prediction while the input width stays 105. The default main model retains those channels.

`--interaction-only` disables node supervision and changes checkpoint selection/early stopping to validation edge AUPRC. This task-specific command is separate from the epitope main model; it does not assert equivalence to any earlier interaction-only checkpoint protocol.

## Output files

`outputs/checkpoints/<run_id>/` contains launch settings, best/last checkpoints and the trainer's summaries. Checkpoints include the configuration and model state. `predict.py` strictly loads the state dictionary and uses the saved model configuration, including feature masking and pooling.

Continuous probabilities do not depend on a classification threshold. `predict.py` therefore exports probabilities and ranking metrics only. Use the training run's frozen validation thresholds when calculating F1, MCC or balanced accuracy; do not optimize thresholds on test labels.

On a new machine, run:

```bash
python train.py --split ratio --check
python train.py --split group --check
python tests/smoke.py
```

The released source retains state-dictionary names, model construction order and unused constructed surface modules for compatibility. It removes debug output, unrelated model registrations, old preprocessing command blocks and machine-bound launch scripts. The scientific forward path is preserved.
