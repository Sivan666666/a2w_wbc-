"""Record the reused project environment without simulation or CUDA initialization."""
import os,sys,json,hashlib,subprocess,importlib.metadata as metadata
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import isaacgym
import numpy as np
import torch
root=Path('/data/zyf/unifp');out=Path(sys.argv[1]);assert not out.exists()
versions={}
for name in ('numpy','torch','isaacgym','imageio','imageio-ffmpeg','Pillow'):
 try:versions[name]=metadata.version(name)
 except metadata.PackageNotFoundError:versions[name]='not registered; module path recorded'
modules={'numpy':np.__file__,'torch':torch.__file__,'torch_C':torch._C.__file__,'isaacgym':isaacgym.__file__}
assert sys.executable==str(root/'envs/unifp/bin/python')
assert all(str(Path(v).resolve()).startswith(str(root)) for v in modules.values())
assert not torch.cuda.is_initialized()
launch=json.loads((root/'runs/a2wz1-reward10k-train-a01/launch.json').read_text())
gpu=subprocess.check_output(['nvidia-smi','-i',launch['gpu_uuid'],'--query-gpu=uuid,name,driver_version','--format=csv'],text=True)
dictout={'scope':'Offline environment snapshot after training; runtime import paths and cache roots are separately recorded in each run','python_executable':sys.executable,'python_version':sys.version,'prefix':sys.prefix,'versions':versions,'torch_compiled_cuda':torch.version.cuda,'module_paths':modules,'cuda_initialized':False,'gpu_driver':gpu,'environment':{k:os.environ.get(k) for k in ('UNIFP_ROOT','UNIFP_CODE','PYTHONPATH','LD_LIBRARY_PATH','TORCH_EXTENSIONS_DIR','XDG_CACHE_HOME','TMPDIR','CUDA_CACHE_PATH','OMP_NUM_THREADS','MKL_NUM_THREADS','WANDB_MODE')},'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
out.write_text(json.dumps(dictout,indent=2)+'\n');print(json.dumps(dictout))
