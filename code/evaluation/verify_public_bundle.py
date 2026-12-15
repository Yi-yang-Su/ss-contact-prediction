"""Verify the prepared repository without external data, credentials or network."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,re,zipfile
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);args=ap.parse_args()
if not __debug__: raise RuntimeError('Run without -O')
root=args.root.resolve();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
payload=[p for p in root.rglob('*') if p.is_file() and not any(x in p.parts for x in ['.git','__pycache__','.pytest_cache'])]
checksums={}
for line in (root/'SHA256SUMS').read_text().splitlines():
 digest,rel=line.split('  ',1);assert rel not in checksums;checksums[rel]=digest
expected={str(p.relative_to(root)) for p in payload if p.name!='SHA256SUMS'}
assert set(checksums)==expected,(set(checksums)^expected)
for rel,h in checksums.items():assert sha(root/rel)==h,rel
for folder in ['tables','manifests']:
 with (root/folder/'index.tsv').open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
 indexed={r['file'] for r in rows}
 assert indexed=={str(p.relative_to(root)) for p in (root/folder).rglob('*') if p.is_file() and p!=root/folder/'index.tsv'}
 for r in rows:assert sha(root/r['file'])==r['sha256'],r['file']
with (root/'configs/index.tsv').open() as f:configs=list(csv.DictReader(f,delimiter='\t'))
assert {r['path'] for r in configs}=={str(p.relative_to(root)) for p in (root/'configs').rglob('*.json')}
for r in configs:assert sha(root/r['path'])==r['sha256']
p1=[r for r in configs if r['path'].startswith('configs/p1/')]
assert len(p1)==9 and {r['seed'] for r in p1}=={'123','2024','3407'}
pattern='|'.join([re.escape('/'+'data'+'/'+'syy'),re.escape('/'+'home'+'/'),'@'+'mails','@'+'gmail','ANTHRO'+'PIC_',r'sk'+'-'+r'[A-Za-z0-9]{10,}',r'[A-Za-z0-9_.+-]+@' + r'[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w.:-])'])
bad=re.compile(pattern)
for p in payload:
 assert p.suffix.lower() not in ['.pt','.ckpt','.safetensors','.pdb','.cif','.mmcif','.dssp','.h5','.hdf5','.png','.pdf','.log'],p
 if p.suffix=='.xlsx':
  with zipfile.ZipFile(p) as z:text='\n'.join(z.read(n).decode() for n in z.namelist() if n.endswith(('.xml','.rels')))
 elif p.suffix=='.gz':text=gzip.decompress(p.read_bytes()).decode()
 else:text=p.read_text()
 assert bad.search(text) is None,p
 assert not re.search(r'GPU-' + r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-',text),p
 assert not p.is_symlink(),p
for sheet,blocks in json.loads((root/'tables/supplementary/table_sources.json').read_text()).items():
 for item in blocks:
  assert sha(root/item['path'])==item['sha256']
  assert sha(root/'tables/supplementary/Additional_file_2_Supplementary_Tables.xlsx')==item['workbook_sha256']
for item in json.loads((root/'build/approved_supplementary_figure_replay.json').read_text()).values():
 for field in ('script','source_receipt'):
  p=(root/item[field]).resolve()
  assert p.is_relative_to(root) and sha(p)==item[field+'_sha256']
 for subset in json.loads(p.read_text()).values():
  for binding in subset:
   q=(root/binding['path']).resolve()
   assert q.is_relative_to(root) and sha(q)==binding['sha256']
print(json.dumps(dict(status='PASS',files=len(payload),bytes=sum(p.stat().st_size for p in payload),P1_configs=len(p1),refit_configs=len(configs)-9,hashes_verified=len(checksums),network_used=False),indent=2))
