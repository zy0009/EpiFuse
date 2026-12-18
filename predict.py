"""Export epitope probabilities and optional within-complex contact matrices."""
import argparse
import csv
import json
from pathlib import Path

from epifuse_cli import configure_device, load_graphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--splits', help='Optional split dictionary; omit to predict every input graph')
    parser.add_argument('--split', choices=['ratio','group','predefined'], default='ratio')
    parser.add_argument('--subset', choices=['train','valid','test'], default='test')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--output', required=True)
    parser.add_argument('--contacts', action='store_true')
    args = parser.parse_args()
    configure_device(args.gpu)
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from torch_geometric.data import Batch
    from model.factory import create_model
    from data.data_splits import get_dataset_splits, validate_split_compatibility
    from data.schema import validate_graph
    torch.set_num_threads(3)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(checkpoint['config'])
    device = torch.device('cpu' if args.gpu == 'cpu' else f'cuda:{args.gpu}')
    model = create_model(cfg).to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    graphs = load_graphs(args.data)
    indices = list(range(len(graphs)))
    if args.splits:
        method = 'predefined' if args.split == 'predefined' else f'epitope_{args.split}'
        split_cfg = OmegaConf.create({'method':method,'seed':int(cfg.seed)})
        # Explicit split selection must never fall back to a random test split.
        if method != 'predefined':
            from data.data_splits import get_asep_splits
            splits = get_asep_splits(args.splits, method)
        else:
            splits = get_dataset_splits(args.splits,len(graphs),split_cfg)
        validate_split_compatibility(len(graphs),splits,method)
        indices = list(map(int,splits[args.subset]))
    destination = Path(args.output).resolve()
    destination.mkdir(parents=True,exist_ok=False)
    y_all, p_all, complex_rows = [], [], []
    with (destination/'epitope_predictions.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset_index','complex_id','residue_index','probability','label'])
        with torch.inference_mode():
            for index in indices:
                graph = graphs[index]
                validate_graph(graph)
                batch = Batch.from_data_list([graph]).to(device)
                outputs = model(batch)
                p = outputs['epitope_prob'].detach().cpu().numpy().reshape(-1)
                y = graph['ag_res'].y.cpu().numpy().reshape(-1) if 'y' in graph['ag_res'] else None
                code = str(getattr(graph,'complex_id',index))
                for residue,value in enumerate(p):
                    writer.writerow([index,code,residue,float(value),'' if y is None else int(y[residue])])
                if y is not None:
                    y_all.append(y); p_all.append(p)
                    from sklearn.metrics import average_precision_score, roc_auc_score
                    complex_rows.append({'complex_id':code,'dataset_index':index,
                        'auprc':float(average_precision_score(y,p)) if y.sum()>0 else None,
                        'auroc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None})
                if args.contacts:
                    if 'interaction_matrix' not in outputs or str(cfg.model.name) == 'epifuse_direct_node':
                        raise ValueError('This checkpoint has no trained contact scoring head')
                    logits = outputs['interaction_matrix'].detach().cpu()
                    np.savez_compressed(destination/f'contact_{index:05d}.npz',complex_id=code,
                        logits=logits.numpy(),probability=torch.sigmoid(logits).numpy())
    summary = {'complexes':len(indices),'checkpoint':Path(args.checkpoint).name,
               'subset':args.subset if args.splits else 'all-input-graphs'}
    if y_all:
        from sklearn.metrics import average_precision_score, roc_auc_score
        y,p = np.concatenate(y_all),np.concatenate(p_all)
        summary.update(epitope_micro_auprc=float(average_precision_score(y,p)),
            epitope_micro_auroc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None)
        for metric in ('auprc','auroc'):
            values = [row[metric] for row in complex_rows if row[metric] is not None]
            summary[f'epitope_macro_{metric}'] = float(np.mean(values)) if values else None
        (destination/'per_complex_metrics.json').write_text(json.dumps(complex_rows,indent=2),encoding='utf-8')
    (destination/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
