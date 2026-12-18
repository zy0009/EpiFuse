"""Validate the prepared input contract without modifying graph features."""
def validate_graph(graph, training=False):
    import torch
    sizes = {}
    for name in ('ag_res','ab_res'):
        assert name in graph.node_types, f'Missing {name}'
        node = graph[name]
        n = node.x.shape[0]
        assert n > 0 and node.x.shape == (n,105), f'{name}.x must be [N,105]'
        assert node.pos.shape == (n,3), f'{name}.pos must be [N,3]'
        assert torch.isfinite(node.x).all() and torch.isfinite(node.pos).all()
        sizes[name] = n
        if training:
            assert node.y.reshape(-1).shape == (n,)
            assert torch.all((node.y == 0) | (node.y == 1))
        for relation in range(4):
            key = (name,f'r{relation}',name)
            assert key in graph.edge_types, f'Missing relation {key}; use empty tensors if absent'
            edge = graph[key]
            assert edge.edge_index.dtype == torch.long
            assert edge.edge_index.ndim == 2 and edge.edge_index.shape[0] == 2
            assert edge.edge_attr.shape == (edge.edge_index.shape[1],100)
            assert torch.isfinite(edge.edge_attr).all()
            if edge.edge_index.numel():
                assert edge.edge_index.min() >= 0 and edge.edge_index.max() < n
    key = ('ag_res','interacts','ab_res')
    if training or key in graph.edge_types:
        assert key in graph.edge_types, 'Training requires a contact-label store, including for zero contacts'
        pairs = graph[key].edge_index
        assert pairs.dtype == torch.long and pairs.ndim == 2 and pairs.shape[0] == 2
        if pairs.numel():
            assert pairs.min() >= 0
            assert pairs[0].max() < sizes['ag_res'] and pairs[1].max() < sizes['ab_res']
    return sizes
