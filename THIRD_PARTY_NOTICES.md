# Code lineage and third-party material

EpiFuse builds on the EpiFormer research code in the originating workspace. Shared files and class names such as `EpiformerModel`, `EpiformerEncoder`, `decoder.py`, `res_mp.py`, `loss.py` and training utilities retain that lineage. This cleaned distribution does not assert that every shared component was newly authored for EpiFuse.

The project uses PyTorch, PyTorch Geometric, torch-scatter, NumPy, SciPy, scikit-learn, pandas, Biopython, Hydra, OmegaConf, TorchMetrics, Matplotlib and tqdm. These packages are installed separately and remain governed by their own licenses.

AsEP and SAbDab data are external resources, not included in this repository. Their data-use and redistribution terms apply independently. AsEP resources: <https://github.com/biochunan/AsEP-dataset> and <https://zenodo.org/records/11495514>.

No dataset, trained checkpoint, third-party paper, reviewer document, private experiment log, language-model embedding or server credential is bundled in this release.
