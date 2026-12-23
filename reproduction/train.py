"""Launch NERO whole-body residual training in the current Isaac Lab environment."""
import os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
paths=[str(root/'reproduction'),str(root/'source/LeggedManip_Lab')]
os.environ['PYTHONPATH']=os.pathsep.join(paths+[os.environ.get('PYTHONPATH','')])
os.execv(sys.executable,[sys.executable,str(root/'reproduction/apn_force/run.py'),*sys.argv[1:]])
