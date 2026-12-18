"""Build PLM-free graphs from filtered PDBs and an explicitly aligned manifest."""
import argparse
import json
from pathlib import Path

from epifuse_cli import ROOT


def build_graph(record, base):
    import torch
    from torch_geometric.data import HeteroData
    from data.construct_res_graphs_tensor import ResidueGraphBuilder
    builder = ResidueGraphBuilder(include_local_frame=True, chain_aware_backbone_angles=False)
    graph = HeteroData()
    mapping = {}
    for name, prefix in [('ag_res', 'antigen'), ('ab_res', 'antibody')]:
        pdb = base / record[f'{prefix}_pdb']
        residues = builder.extract_residues(str(pdb))
        if not residues:
            raise ValueError(f'No CA-containing protein residues in {pdb}')
        mapping[name] = [{'chain':r['chain_id'], 'residue_number':int(r['res_id']),
                          'insertion_code':r['icode'], 'residue_name':r['resname']} for r in residues]
        graph[name].x = builder.compute_residue_features(residues)
        edges, positions, attributes = builder.build_multi_relational_graph(residues)
        graph[name].pos = positions
        if f'{prefix}_labels' in record:
            labels = torch.as_tensor(record[f'{prefix}_labels'], dtype=torch.float32)
            if labels.shape != (len(residues),) or not torch.all((labels == 0) | (labels == 1)):
                raise ValueError(f'{prefix}_labels must be binary and match PDB residue order')
            graph[name].y = labels
        for relation in range(4):
            pairs = edges[relation]
            store = graph[name, f'r{relation}', name]
            store.edge_index = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()
            store.edge_attr = (torch.stack([attributes[(i,j,relation)] for i,j in pairs])
                               if pairs else torch.empty((0,100)))
    # These are supervision labels, not encoder cross-chain input edges.
    if 'contact_pairs' in record:
        graph['ag_res','interacts','ab_res'].edge_index = torch.tensor(
            record['contact_pairs'], dtype=torch.long).reshape(-1,2).T.contiguous()
    graph.complex_id = str(record['complex_id'])
    return graph, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='JSON list; PDB paths relative to this manifest')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import torch
    from data.schema import validate_graph
    manifest = Path(args.manifest).resolve()
    records = json.loads(manifest.read_text(encoding='utf-8'))
    graphs, mappings, splits = [], [], {'train':[], 'valid':[], 'test':[]}
    for record in records:
        graph, mapping = build_graph(record, manifest.parent)
        validate_graph(graph, training='split' in record)
        if any(str(g.complex_id) == str(graph.complex_id) for g in graphs):
            raise ValueError(f'Duplicate complex_id: {graph.complex_id}')
        if 'split' in record:
            name = 'valid' if record['split'] == 'val' else record['split']
            if name not in splits:
                raise ValueError(f'Unknown split: {name}')
            splits[name].append(len(graphs))
        graphs.append(graph)
        mappings.append({'complex_id':graph.complex_id, **mapping})
    if not graphs:
        raise ValueError('Empty manifest')
    if any(splits.values()):
        if sum(map(len,splits.values())) != len(graphs) or not all(splits.values()):
            raise ValueError('Provide a split for every record, with nonempty train/valid/test sets')
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, output)
    output.with_suffix('.residues.json').write_text(json.dumps(mappings, indent=2), encoding='utf-8')
    if any(splits.values()):
        torch.save({key:torch.tensor(value,dtype=torch.long) for key,value in splits.items()},
                   output.with_suffix('.splits.pt'))
    print(f'Saved {len(graphs)} graphs to {output}')


if __name__ == '__main__':
    main()
