"""Portable configuration handling shared by the public entry points."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

VARIANTS = {
    'full': {},
    'wo-routing': {'model.name': 'epifuse_contact_consistency'},
    'wo-consistency': {'model.decoder.contact_consistency.mode': 'off'},
    'wo-logsumexp': {'model.name': 'epifuse_max_pooling', 'model.decoder.sampling_strat': 'max_row'},
    'wo-encoder-attention': {'model.epiformer.cross_attn_mode': 'none'},
    'wo-decoder-attention': {'model.name': 'epifuse_no_decoder_cross'},
    'wo-egnn': {'model.name': 'epifuse_no_egnn'},
    'node-head': {'model.name': 'epifuse_direct_node',
                  'loss.edge_prediction.enabled': False,
                  'loss.auxiliary_distance.enabled': False,
                  'loss.edge_count_regularizer.enabled': False,
                  'loss.node_prediction.edge_node_consistency_enabled': False},
    'antigen-only': {'model.name': 'epifuse_antigen_only',
                     'model.epiformer.cross_attn_mode': 'none',
                     'model.decoder.predict_distances': False,
                     'loss.edge_prediction.enabled': False,
                     'loss.auxiliary_distance.enabled': False,
                     'loss.contrastive.enabled': False,
                     'loss.force.enabled': False,
                     'loss.walle.enabled': False,
                     'loss.edge_count_regularizer.enabled': False,
                     'loss.node_prediction.edge_node_consistency_enabled': False},
}


def set_value(config, path, value):
    target = config
    keys = path.split('.')
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    target[keys[-1]] = value


def build_config(args):
    config_path = Path(args.config).expanduser() if args.config else ROOT / 'configs' / f'{args.split}.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    for key, value in VARIANTS[args.variant].items():
        set_value(config, key, value)
    config.update(seed=args.seed, gpu_id=0 if args.gpu == 'cpu' else int(args.gpu),
                  resume=False, logging_method='none', num_threads=args.workers)
    config['dataset']['split']['seed'] = args.seed
    if args.data:
        config['dataset']['data_path'] = str(Path(args.data).expanduser().resolve())
    if args.splits:
        config['dataset']['split']['split_dict_path'] = str(Path(args.splits).expanduser().resolve())
    if args.predefined:
        config['dataset']['split']['method'] = 'predefined'
    if args.epochs is not None:
        config['hparams']['train']['num_epochs'] = args.epochs
    if args.batch_size is not None:
        config['hparams']['train']['batch_size'] = args.batch_size
    if args.no_frame:
        config['model']['epiformer']['feature_mask'] = 'no_frame'
    if args.interaction_only:
        if args.variant in {'antigen-only', 'node-head'}:
            raise ValueError('This variant has no trained pair-contact head.')
        config['loss']['node_prediction']['enabled'] = False
        config['model']['threshold_calibration']['enabled'] = False
        # Select the checkpoint by the task being trained, using validation only.
        for callback in ('early_stopping', 'model_checkpoint'):
            config['callbacks'][callback].update(monitor='edge_auprc', mode='max')
    output = Path(args.output).expanduser().resolve()
    config['callbacks']['model_checkpoint']['dirpath'] = str(output / 'checkpoints')
    config['results_dir'] = str(output)
    config['run_id'] = args.run_id or f'epifuse_{args.split}_{args.variant}_s{args.seed}_{datetime.now():%Y%m%d-%H%M%S-%f}'
    for parent,key in ((config['dataset'],'data_path'),(config['dataset']['split'],'split_dict_path')):
        value=Path(parent[key]).expanduser()
        parent[key]=str(value.resolve() if value.is_absolute() else (ROOT/value).resolve())
    config['data_dir'] = str(Path(config['dataset']['data_path']).expanduser().resolve().parent)
    return config


def configure_device(gpu):
    # Called before importing torch; cpu is usable even on a GPU host.
    if gpu == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif not gpu.isdecimal():
        raise ValueError('--gpu must be a nonnegative CUDA index or cpu')


def load_graphs(path):
    import torch
    graphs = torch.load(str(path), map_location='cpu', weights_only=False)
    if not isinstance(graphs, (list, tuple)) or not graphs:
        raise ValueError('Expected a non-empty list of PyG HeteroData graphs')
    return graphs
