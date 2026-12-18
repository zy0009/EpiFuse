"""Model registry for the released EpiFuse and its documented controls."""
from model.epifuse_contact_consistency import EpiFuseContactConsistencyModel
from model.epifuse_relation_routing import EpiFuseRelationRoutingAttentionModel
from model.epifuse_core_ablation import EpiFuseMaxPoolingModel, EpiFuseAntigenOnlyModel
from model.epifuse_major_ablation import EpiFuseDirectNodeModel, EpiFuseNoEGNNModel
from model.epifuse_no_decoder_cross import EpiFuseNoDecoderCrossModel

MODEL_FACTORIES = {
    'epifuse_relation_routing_attention': EpiFuseRelationRoutingAttentionModel,
    'epifuse_contact_consistency': EpiFuseContactConsistencyModel,
    'epifuse_max_pooling': EpiFuseMaxPoolingModel,
    'epifuse_antigen_only': EpiFuseAntigenOnlyModel,
    'epifuse_direct_node': EpiFuseDirectNodeModel,
    'epifuse_no_egnn': EpiFuseNoEGNNModel,
    'epifuse_no_decoder_cross': EpiFuseNoDecoderCrossModel,
}


def create_model(cfg):
    name = str(cfg.model.name)
    if name not in MODEL_FACTORIES:
        raise ValueError(f'Unknown model {name!r}; supported: {sorted(MODEL_FACTORIES)}')
    return MODEL_FACTORIES[name](cfg)
