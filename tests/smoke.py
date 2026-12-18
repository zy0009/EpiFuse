"""CPU checks for model controls, graph batching, gradients and input isolation.

Synthetic inputs verify software behavior, not predictive performance.
"""
import copy
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import epifuse_cli
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, HeteroData
from model.factory import create_model
from model.loss import hierarchical_loss
from data.schema import validate_graph


def graph(na=6,nb=4):
    result=HeteroData()
    for name,n in [('ag_res',na),('ab_res',nb)]:
        result[name].x=torch.randn(n,105)
        result[name].pos=torch.randn(n,3)*3
        result[name].y=(torch.arange(n)%3==0).float()
        for relation in range(4):
            edge=result[name,f'r{relation}',name]
            pairs=torch.stack([torch.arange(n),torch.roll(torch.arange(n),1)])
            edge.edge_index=pairs if relation!=3 else torch.empty((2,0),dtype=torch.long)
            edge.edge_attr=torch.randn(edge.edge_index.shape[1],100)
    result['ag_res','interacts','ab_res'].edge_index=torch.tensor([[0,3],[0,2]])
    result.complex_id='synthetic'
    validate_graph(result,training=True)
    return result


def main():
    torch.set_num_threads(2)
    reports=[]
    for split in ('ratio','group'):
        for variant,changes in epifuse_cli.VARIANTS.items():
            torch.manual_seed(42)
            config=json.loads((ROOT/f'configs/{split}.json').read_text())
            for key,value in changes.items():
                epifuse_cli.set_value(config,key,value)
            cfg=OmegaConf.create(config)
            model=create_model(cfg).cpu().eval()
            g1,g2=graph(),graph(7,5)
            batch=Batch.from_data_list([g1,g2])
            result=model(batch.clone())
            assert result['epitope_prob'].shape==(13,)
            assert torch.isfinite(result['epitope_prob']).all()
            assert ((result['epitope_prob']>=0)&(result['epitope_prob']<=1)).all()
            # Ground-truth labels must not enter forward prediction.
            changed=batch.clone()
            changed['ag_res'].y=1-changed['ag_res'].y
            changed['ab_res'].y=1-changed['ab_res'].y
            changed['ag_res','interacts','ab_res'].edge_index=torch.empty((2,0),dtype=torch.long)
            with torch.no_grad():
                other=model(changed)['epitope_prob']
                one=model(Batch.from_data_list([g1]))['epitope_prob']
            torch.testing.assert_close(result['epitope_prob'],other,rtol=0,atol=0)
            torch.testing.assert_close(result['epitope_prob'][:6],one,rtol=1e-4,atol=1e-6)
            unlabeled=batch.clone()
            del unlabeled['ag_res'].y
            del unlabeled['ab_res'].y
            del unlabeled['ag_res','interacts','ab_res']
            with torch.no_grad():
                prediction=model(unlabeled)['epitope_prob']
            torch.testing.assert_close(result['epitope_prob'],prediction,rtol=0,atol=0)
            # The actual training objective must produce finite gradients.
            model.train()
            outputs=model(batch.clone())
            loss,components=hierarchical_loss(outputs,batch,torch.device('cpu'),cfg,model=model,epoch=1,return_components=True)
            assert torch.isfinite(loss)
            loss.backward()
            gradients=[p.grad for p in model.parameters() if p.grad is not None]
            assert gradients and all(torch.isfinite(g).all() for g in gradients)
            reports.append({'split':split,'variant':variant,'parameters':sum(p.numel() for p in model.parameters()),
                            'loss':float(loss.detach()),'passed':True})
    print(json.dumps(reports,indent=2))


if __name__=='__main__': main()
