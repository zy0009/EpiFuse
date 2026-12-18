# Data contract and preparation

## Prepared graphs

The input is a `torch.save`-serialized **list** of PyG `HeteroData` graphs. Historical `.pkl` filenames are accepted; these files must be torch serialization files, not arbitrary pickle containers. Load dataset/checkpoint files only from sources you trust because PyTorch 2.2 uses pickle-based loading.

| Store | Attribute | Shape | Meaning |
| --- | --- | --- | --- |
| `ag_res` | `x` | `[N_ag,105]` | Antigen residue features |
| `ab_res` | `x` | `[N_ab,105]` | Antibody CDR residue features |
| both node types | `pos` | `[N,3]` | Cα coordinates in Å |
| both node types | `y` | `[N]` | Binary node labels; training/evaluation only |
| `(node,r0,node)` … `(node,r3,node)` | `edge_index` | `[2,E]` | Intrachain relation edges, int64 |
| each relation | `edge_attr` | `[E,100]` | Intrachain edge features |
| `(ag_res,interacts,ab_res)` | `edge_index` | `[2,E_contact]` | True contact pairs, antigen index first; supervision only |
| graph | `complex_id` | string | Stable identifier |

Absent relations are represented by `[2,0]` indices and `[0,100]` features. Prediction does not require `y` or the contact-label store. PLM and surface features in historical graph files are ignored by the default release configurations. `python tests/smoke.py` checks that forward predictions do not depend on true labels or true contact edges.

## Feature definition

The released builder preserves the feature definition used for the current checkpoints:

| Node channels | Description |
| --- | --- |
| 0–19 | Amino-acid type, one-hot |
| 20–35 | Sinusoidal sequence-position encoding |
| 36–47 | Sine/cosine encodings of six backbone angles |
| 48–95 | Cα-to-C/N/O distances, each expanded into 16 radial basis channels |
| 96–104 | Flattened 3×3 local basis constructed from N, Cα and C |

The nine frame values are **basis-vector components, not three atom positions**. They are expressed in the input coordinate system and change under global rotation. The model uses chain-internal distances/edges without supplying explicit cross-chain distances to attention. This does not imply global rotation invariance or absence of all implicit relative-orientation information.

The builder's radial basis centers are 16 evenly spaced values from 0 to 20 Å, with width 1.0; the implementation is authoritative for the exact expression. Edge features have width **100**: relation indicator 4 + relative-position encoding 16 + distance RBFs 64 + local direction components 12 + relative quaternion 4. Quaternion order is `[w,x,y,z]`.

Four edge relations are used independently on each side:

1. `r0`: same-PDB-chain residue-number separation 1.
2. `r1`: same-PDB-chain residue-number separation 2.
3. `r2`: up to 10 nearest Cα neighbors within the supplied molecular side.
4. `r3`: Cα distance below 8 Å, excluding directed edges already present in `r0`–`r2`.

Relations can overlap except for the exclusion defining `r3`. CDR-local contact refinement uses a separate neighborhood: up to six antibody-side neighbors within 8 Å, with mixing coefficient 0.2.

Residues without Cα and non-protein heterogens are skipped by the builder. Atom fallbacks and legacy backbone-angle behavior are retained for checkpoint compatibility. In particular, `chain_aware_backbone_angles=False` is the current preprocessing default; changing it creates a different feature pipeline. Use one structural model per input PDB and provide already selected chains/residues.

## Manifest-based graph construction

`prepare_data.py` accepts a JSON list. Paths are relative to the manifest. Example **schema**, with illustrative labels and indices:

```json
[
  {
    "complex_id": "example_complex",
    "antigen_pdb": "filtered/example_antigen_surface.pdb",
    "antibody_pdb": "filtered/example_antibody_cdr.pdb",
    "antigen_labels": [1, 0, 0],
    "antibody_labels": [0, 1],
    "contact_pairs": [[0, 1]],
    "split": "train"
  }
]
```

The shown label lengths are placeholders. Real labels must match **the actual builder residue order and counts** after filtering. Contact pairs use zero-based indices into these same residue lists. Map labels by sequence/residue identity before generating the manifest; matching array lengths alone does not establish a correct mapping.

```bash
python prepare_data.py --manifest /path/to/manifest.json --output datasets/custom/graphs.pt
```

The output includes `graphs.pt` and `graphs.residues.json` with residue identifiers. If `split` is supplied, every record must have a split and the manifest must contain nonempty `train`, `valid` (or `val`) and `test` sets; a `graphs.splits.pt` file is then written. Omit labels, contact pairs and split fields for unlabeled inference inputs.

Surface extraction, solvent accessibility calculation, CDR numbering and bound-complex contact labeling are **upstream inputs** to this interface. The entry point does not infer them from an unfiltered PDB. To reproduce a benchmark, use its original filtered structures and aligned contact labels. When training with the distance auxiliary task, the two sides' coordinates must remain in their corresponding bound-complex coordinate system.

## Split files

The corrected AsEP split file contains:

```python
{
    "epitope_ratio": {"train": LongTensor(...), "val": LongTensor(...), "test": LongTensor(...)},
    "epitope_group": {"train": LongTensor(...), "val": LongTensor(...), "test": LongTensor(...)}
}
```

The prepared AsEP graph list contains 1,721 complexes after excluding `5nj6_0P` and `5ies_0P`. The split indices must refer to this **corrected list order**, not the original unfiltered list. Ratio counts are 1,383 / 170 / 168; group counts are 1,382 / 170 / 169. Obtain or regenerate the matching index file alongside preprocessing; a split dictionary without its graph-order mapping is insufficient for reproduction.

For other datasets, including SAbDab, use a flat dictionary with `train`, `valid` (or `val`) and `test` indices, and pass `--predefined`. Keep clusters separated according to the dataset's protocol. Do not select an arbitrary new random split when recreating a published experiment.
