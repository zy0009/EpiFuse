"""Exercise preparation, one-epoch CPU training and prediction on synthetic PDBs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]


def run(*arguments):
    result=subprocess.run([sys.executable,*map(str,arguments)],cwd=ROOT,capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError(f'{arguments}\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}')
    return result.stdout


def pdb(path,chain,count):
    rows=[]
    for residue in range(count):
        for atom,offset,element in [('N',(-1.1,.5,.1),'N'),('CA',(0,0,0),'C'),
                                    ('C',(1.2,.7,.2),'C'),('O',(1.7,1.3,-.1),'O')]:
            x=residue*3.4+offset[0]
            y=(residue%2)*.4+offset[1]
            z=(residue%3)*.3+offset[2]
            rows.append(f'ATOM  {len(rows)+1:5d} {atom:^4s} ALA {chain}{residue+1:4d}    '
                        f'{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{20.:6.2f}          {element:>2s}\n')
    path.write_text(''.join(rows)+'TER\nEND\n')


def main():
    with tempfile.TemporaryDirectory(prefix='epifuse_integration_') as name:
        folder=Path(name)
        pdb(folder/'ag.pdb','A',6)
        pdb(folder/'ab.pdb','B',4)
        records=[]
        for i,split in enumerate(['train','train','valid','test']):
            records.append(dict(complex_id=f'synthetic_{i}',antigen_pdb='ag.pdb',antibody_pdb='ab.pdb',
                                antigen_labels=[1,0,0,1,0,0],antibody_labels=[1,0,1,0],
                                contact_pairs=[[0,0],[3,2]],split=split))
        (folder/'manifest.json').write_text(json.dumps(records))
        run('prepare_data.py','--manifest',folder/'manifest.json','--output',folder/'graphs.pt')
        import torch
        sys.path.insert(0,str(ROOT))
        import epifuse_cli
        from data.schema import validate_graph
        graphs=torch.load(folder/'graphs.pt',weights_only=False)
        assert len(graphs)==4
        for graph in graphs:
            validate_graph(graph,training=True)
        for split in ('ratio','group'):
            run('train.py','--split',split,'--predefined','--data',folder/'graphs.pt',
                '--splits',folder/'graphs.splits.pt','--gpu','cpu','--workers','0','--epochs','1',
                '--batch-size','2','--output',folder/split,'--run-id','integration')
            checkpoint=folder/split/'checkpoints/integration/epifuse_relation_routing_attention_best.pt'
            assert checkpoint.is_file()
            summary=folder/split/'checkpoints/integration/summary'
            assert list(summary.glob('*test_results.csv'))
            run('predict.py','--checkpoint',checkpoint,'--data',folder/'graphs.pt','--splits',
                folder/'graphs.splits.pt','--split','predefined','--gpu','cpu','--contacts',
                '--output',folder/split/'predictions')
            metrics=json.loads((folder/split/'predictions/metrics.json').read_text())
            assert metrics['complexes']==1
            assert (folder/split/'predictions/contact_00003.npz').is_file()
        print(json.dumps({'preparation':True,'ratio_training_and_test':True,'group_training_and_test':True,
                          'prediction_and_contact_export':True,'biological_benchmark':False},indent=2))


if __name__=='__main__': main()
