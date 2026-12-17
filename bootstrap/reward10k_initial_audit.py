import os,sys,json,hashlib
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import numpy as np
import torch
torch.set_num_threads(2)
ROOT=Path('/data/zyf/unifp')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 run=Path(sys.argv[1]);out=Path(sys.argv[2]);assert not out.exists()
 base=ROOT/'deliveries/a2wz1-physical-rand10k-20261124/evidence/a2wz1-physical-rand10k-train-a01'
 paths=[base/'models/model_0.pt',run/'models/model_0.pt'];a,b=[torch.load(x,map_location='cpu') for x in paths]
 same={k:torch.equal(v,b['model_state_dict'][k]) for k,v in a['model_state_dict'].items()}
 assert all(not cp[k]['state'] for cp in (a,b) for k in ('optimizer_state_dict','estimator_optimizer_state_dict'))
 x,y=[np.load(root/'environment.npz') for root in (base,run)]
 env_equal={k:np.array_equal(x[k],y[k]) for k in x.files}
 result=dict(scope='CPU read-only initial model and saved environment comparison; no claim of RNG/trajectory pairing',model_files=[dict(path=str(x),sha256=sha(x)) for x in paths],model_tensor_equal=same,all_model_tensors_equal=all(same.values()),environment_arrays_equal=env_equal,all_environment_arrays_equal=all(env_equal.values()),empty_initial_optimizers=True,iterations=[a['iter'],b['iter']],limitation='Prior training package has no matching full initial observation/root snapshot. GPU dynamics and future random draws can diverge despite equal initial weights/environment arrays.',cuda_initialized=torch.cuda.is_initialized())
 assert not result['cuda_initialized'];out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
