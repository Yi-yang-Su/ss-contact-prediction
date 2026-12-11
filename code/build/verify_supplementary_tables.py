"""Independent XLSX ZIP/XML reader: no openpyxl imports or formula caches."""
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as E
import csv,json,hashlib,math,re,sys
N={'x':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_rows(path):
 with Path(path).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def main(path):
 manifest=json.loads(path.with_suffix('.manifest.json').read_text());assert sha(path)==manifest['sha256'];checks={};all_tokens=set()
 with ZipFile(path) as z:
  wb=E.fromstring(z.read('xl/workbook.xml'));sheets=wb.find('x:sheets',N)
  assert [x.attrib['name'] for x in sheets]==['S1','S3','S4','S6','S7','S8','S9']
  shared=[]
  if 'xl/sharedStrings.xml' in z.namelist():
   shared=[''.join(x.itertext()) for x in E.fromstring(z.read('xl/sharedStrings.xml'))]
  for i,sheet in enumerate(sheets,1):
   name=sheet.attrib['name'];expected=manifest['sheets'][name];root=E.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'));actual={};cell_checks=0;tokens=0
   for row in root.findall('x:sheetData/x:row',N):
    rn=int(row.attrib['r']);actual[rn]={}
    for cell in row:
     assert cell.find('x:f',N) is None,'Unexpected formula'
     letters=re.match('[A-Z]+',cell.attrib['r'])[0];ci=0
     for ch in letters:ci=ci*26+ord(ch)-64
     kind=cell.attrib.get('t');v=cell.find('x:v',N)
     if kind=='inlineStr':value=''.join(t.text or '' for t in cell.findall('.//x:t',N))
     elif kind=='s':value=shared[int(v.text)]
     elif v is None:value=None
     elif kind=='b':value=v.text=='1'
     else:value=float(v.text)
     actual[rn][ci]=value
   assert max(actual)==expected['total_rows']
   assert str(actual[max(actual)][1]).startswith('PENDING: ')
   first='\n'.join(str(v) for v in actual[1].values())
   assert '# tokens:' in first and 'generated: 2026-11-29' in first
   for bi,b in enumerate(expected['blocks'],1):
    ref=b['source'];assert sha(ref['path'])==ref['sha256'];assert ref['path'] in first and ref['sha256'] in first
    rr=read_rows(ref['path'])
    with Path(ref['path']).open() as source_file:assert next(csv.reader(source_file,delimiter='\t'))==b['source_columns']
    selected=[(n,r) for n,r in enumerate(rr,2) if not ref['select'] or all(r[k]==v for k,v in ref['select'].items())]
    assert len(selected)==b['rows'];assert [actual[b['header_row']].get(c) for c in range(1,len(b['headers'])+1)]==b['headers']
    for offset,(source_row,r) in enumerate(selected):
     cells=actual[b['first_data_row']+offset];assert cells[1]==source_row and cells[2]=='PREFREEZE_PLACEHOLDERS'
     for ci,(field,v) in enumerate(r.items(),3):
      a=cells.get(ci);cell_checks+=1
      if isinstance(a,str) and a.startswith('{{'+name+'_B'):
       target='{{'+name+'_B'+str(bi)+'_R'+str(source_row)+'_'+re.sub('[^A-Za-z0-9]','_',field).upper()+'}}'
       assert a==target and v and a not in all_tokens;all_tokens.add(a);tokens+=1
      elif v=='':assert a is None,(name,source_row,field,a)
      elif isinstance(a,(float,int)):
       assert math.isclose(a,float(v),rel_tol=1e-14,abs_tol=1e-14),(field,a,v)
       if name!='S1':assert field in {'seed','matched_seed','seeds','n_seed_runs','rank','position','position1','position0','ECE_bins','bootstrap_reps','rng_seed','percentile','rank_percent','source_row'},('unmasked numeric',name,field)
      else:assert a==v,(name,source_row,field,a,v)
   assert tokens==expected['placeholder_cells']
   checks[name]={'status':'passed','rows':expected['total_rows'],'blocks':len(expected['blocks']),'source_cells_checked':cell_checks,'placeholder_cells':tokens,'headers_checked':[b['headers'] for b in expected['blocks']]}
 # Cross-check scientific scope separately from writer-produced row totals.
 src=manifest['sheets']['S1']['blocks'][0]['source']['path'];rr=read_rows(src)
 assert {r['seed'] for r in rr if 'last5' in r['item']}=={'123','2024','3407'}
 assert any('next_i01_' in r['item'] for r in rr) and any('next_i02_' in r['item'] for r in rr)
 rr=read_rows(manifest['sheets']['S3']['blocks'][0]['source']['path']);cohort_key='cohort' if 'cohort' in rr[0] else 'dataset'
 assert len({r[cohort_key] for r in rr})==21
 b=manifest['sheets']['S9']['blocks'][0];rr=read_rows(b['source']['path']);assert len([r for r in rr if r['scheme']=='ss5'])==36
 result={'status':'passed','reader':'stdlib zipfile + ElementTree, no openpyxl and no cached formulas','sha256':sha(path),'checks':checks,'Last5_seeds':[123,2024,3407],'historical_I01_I02':True,'A1_cohorts':21,'quarterly_SS5_rows':36,'unique_placeholder_tokens':len(all_tokens)}
 path.with_suffix('.verification.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='headers_checked'} for k,v in checks.items()}))
if __name__=='__main__':main(Path(sys.argv[1]))
