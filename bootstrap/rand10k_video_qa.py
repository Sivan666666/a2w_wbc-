"""Decode the existing prescribed video, without additional simulation or recording."""
import sys,json,hashlib,os
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import imageio_ffmpeg
from PIL import Image
run=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
video=run/'sequence90s.mp4'
g=imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24',input_params=['-threads','2'])
meta=next(g);count=0
for frame in g:
    if count in (0,750,1250,2000):Image.frombytes('RGB',meta['size'],frame).save(out/('frame-%04d.png'%count))
    count+=1
assert count==2250 and abs(meta['fps']-25)<1e-6 and abs(meta['duration']-90)<.1
result={'passed':True,'frames_decoded':count,'metadata':meta,'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest(),'scope':'Full file decoding and frame count; visual QA separate'}
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
