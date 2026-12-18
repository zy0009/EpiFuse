"""Train EpiFuse on a prepared residue-graph dataset."""
import argparse
import json
import os
from pathlib import Path
import re

from epifuse_cli import ROOT, VARIANTS, build_config, configure_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['ratio', 'group', 'sabdab'], default='ratio',
                        help='Select the reference dataset configuration')
    parser.add_argument('--config', help='Alternative composed JSON configuration')
    parser.add_argument('--data', help='Prepared torch-saved graph list (.pt or legacy .pkl)')
    parser.add_argument('--splits', help='Torch-saved split index dictionary')
    parser.add_argument('--predefined', action='store_true', help='Use flat train/valid/test splits, e.g. SAbDab')
    parser.add_argument('--variant', choices=VARIANTS, default='full')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', default='0', help='CUDA device index, or cpu')
    parser.add_argument('--workers', type=int, default=3, help='DataLoader workers')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--output', default='outputs')
    parser.add_argument('--run-id', help='Unique output directory name')
    parser.add_argument('--no-frame', action='store_true', help='Controlled ablation: zero the last nine node channels')
    parser.add_argument('--interaction-only', action='store_true', help='Disable node supervision and select by validation edge AP')
    parser.add_argument('--dry-run', action='store_true', help='Print the resolved configuration without loading data')
    parser.add_argument('--check', action='store_true', help='Construct the model on CPU; do not train')
    args = parser.parse_args()
    if args.seed < 0 or args.workers < 0 or (args.epochs is not None and args.epochs < 1) or (args.batch_size is not None and args.batch_size < 1):
        parser.error('seed/workers must be nonnegative; epochs/batch-size must be positive')
    if args.run_id and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('--run-id must contain only letters, digits, dot, underscore or hyphen')
    configure_device('cpu' if args.check else args.gpu)
    config = build_config(args)
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    import torch
    from omegaconf import OmegaConf
    from model.factory import create_model
    torch.set_num_threads(3)
    cfg = OmegaConf.create(config)
    if args.check:
        torch.manual_seed(args.seed)
        model = create_model(cfg).cpu()
        print(json.dumps({'model':type(model).__name__, 'parameters':sum(p.numel() for p in model.parameters()),
                          'device':'cpu', 'training_started':False}, indent=2))
        return
    for filename in (cfg.dataset.data_path, cfg.dataset.split.split_dict_path):
        if not Path(filename).is_file():
            raise FileNotFoundError(f'{filename}; see docs/DATA.md for data preparation')
    if args.gpu != 'cpu' and (not torch.cuda.is_available() or int(args.gpu) >= torch.cuda.device_count()):
        raise RuntimeError(f'Requested CUDA device {args.gpu} is unavailable; use --gpu cpu for a CPU check')
    run = Path(cfg.callbacks.model_checkpoint.dirpath) / cfg.run_id
    # An atomic directory creation prevents accidental concurrent reuse of outputs.
    run.mkdir(parents=True, exist_ok=False)
    (run / 'launch_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    os.environ['EPIFORMER_PROJECT_ROOT'] = str(ROOT)
    os.environ['EPIFORMER_CONTROLLED_FOLD_INIT'] = 'true'
    import trainer
    trainer.main.__wrapped__(cfg)


if __name__ == '__main__':
    main()
