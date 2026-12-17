"""Export only frozen lightweight allowlist and the one requested video; verify every byte."""
import sys,json,pathlib,subprocess,shlex,tarfile,hashlib,uuid
ROOT=pathlib.Path('/Users/yu/Data/unifp');name=sys.argv[1]
assert name.startswith(('a2wz1-reward10k-', 'a2wz1-support10k-', 'a2wz1-wheelpose10k-', 'a2wz1-stance-abc-', 'a2wz1-axle-def-')) and '/' not in name
remote='/data/zyf/unifp/deliveries/'+name;target=ROOT/'deliveries'/name
assert not target.exists()
def fetch(path):return subprocess.check_output(['ssh','-o','BatchMode=yes','pro5000','cat '+shlex.quote(path)])
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
materials=json.loads(fetch(remote+'/LOCAL_MATERIALS.json'));receipt_bytes=fetch(remote+'.receipt.json');receipt=json.loads(receipt_bytes)
files=materials['files'];names=sorted(set(files)|{'LOCAL_MATERIALS.json','MANIFEST.sha256'})
for n in names:
 p=pathlib.PurePosixPath(n)
 assert not p.is_absolute() and '..' not in p.parts and p.suffix not in ('.pt','.npz','.bundle','.jsonl'),n
 assert n.startswith(('report/','results/','source/','evidence/')) or n in tuple(f'video/{v}-sequence90s.mp4' for v in 'ABCDEF') or n in ('models/INDEX.json','video/sequence90s.mp4','INDEX.json','COVERAGE.json','PREVIOUS_DELIVERY.json','LOCAL_MATERIALS.json','MANIFEST.sha256'),n
expected_video = [] if name.startswith(('a2wz1-support10k-stopped-', 'a2wz1-wheelpose10k-stopped-')) and 'video/sequence90s.mp4' not in files else ['video/sequence90s.mp4']
if name.startswith('a2wz1-stance-abc-'):
 expected_video = [f'video/{v}-sequence90s.mp4' for v in 'ABC']
 if name.startswith('a2wz1-stance-abc-stopped-'):
  expected_video = [n for n in expected_video if n in files]
if name.startswith('a2wz1-axle-def-'):
 expected_video = [f'video/{v}-sequence90s.mp4' for v in 'DEF']
 if name.startswith('a2wz1-axle-def-stopped-'):
  expected_video = [n for n in expected_video if n in files]
assert [n for n in names if n.endswith('.mp4')]==expected_video
assert sum(v['bytes'] for n,v in files.items() if not n.endswith('.mp4'))<128*1024**2
stage=target.parent/('.staging-'+name+'-'+uuid.uuid4().hex[:8]);stage.mkdir()
cmd='tar -C '+shlex.quote(remote)+' -cf - '+' '.join(shlex.quote(n) for n in names)
proc=subprocess.Popen(['ssh','-o','BatchMode=yes','pro5000',cmd],stdout=subprocess.PIPE)
seen=set()
with tarfile.open(fileobj=proc.stdout,mode='r|') as archive:
 for member in archive:
  assert member.name in names and member.isfile() and member.name not in seen,member.name
  dest=stage/member.name;dest.parent.mkdir(parents=True,exist_ok=True)
  stream=archive.extractfile(member)
  with dest.open('xb') as f:
   for chunk in iter(lambda:stream.read(8388608),b''):f.write(chunk)
  seen.add(member.name)
assert proc.wait()==0 and seen==set(names)
for n,v in files.items():assert (stage/n).stat().st_size==v['bytes'] and digest(stage/n)==v['sha256'],n
assert digest(stage/'MANIFEST.sha256')==receipt['manifest_sha256']
assert digest(stage/'INDEX.json')==receipt['index_sha256']
manifest=dict((n,h) for h,n in (line.split('  ',1) for line in (stage/'MANIFEST.sha256').read_text().splitlines()))
for n in names:
 if n!='MANIFEST.sha256':assert digest(stage/n)==manifest[n],n
stage.rename(target);(target.parent/(name+'.receipt.json')).write_bytes(receipt_bytes)
print(json.dumps({'local_path':str(target),'exported_files':len(names),'full_server_manifest_entries':len(manifest),'all_exported_hashes_match':True,'index_and_manifest_match_external_receipt':True,'local_is_sparse':True,'export_bytes':sum(p.stat().st_size for p in target.rglob('*') if p.is_file())}))
