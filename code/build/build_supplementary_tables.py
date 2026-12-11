"""Assemble seven source-bound supplementary sheets without releasing unfrozen results."""
from pathlib import Path
import csv,json,hashlib,math,re,datetime,argparse
from openpyxl import Workbook
from openpyxl.styles import PatternFill,Font,Alignment
from openpyxl.utils import get_column_letter
ROOT=Path(__file__).resolve().parents[2]
REVIEW=ROOT/'tables/supplementary'
SOURCES=json.loads((REVIEW/'table_sources.json').read_text())
for _blocks in SOURCES.values():
 for _block in _blocks:_block['path']=str(ROOT/_block['path'])
PENDING={
'S1':'Remaining Tier 1/P2 fits and author confirmation; optimizer counters are a 17-fit interim snapshot. Target 2026-12-05 20:00 Asia/Shanghai, conditional on compute-track acceptance.',
'S3':'21-cohort formal grid contains pending scoring rows; root summary covers only part of this grid. C3 target 2026-12-01 20:00; final freeze target 2026-12-05 20:00 Asia/Shanghai.',
'S4':'Matched external scopes and current probes require final C3 acceptance and data freeze. Target 2026-12-05 20:00 Asia/Shanghai.',
'S6':'Tier 1/P2 fits and complete per-class/contact reevaluation remain unfinished. Target 2026-12-05 20:00 Asia/Shanghai.',
'S7':'Archived P4/definition comparisons are explicitly scoped; current tests and all final results await freeze. Target 2026-12-05 20:00 Asia/Shanghai.',
'S8':'Exploratory single-seed screens are distinct from the ongoing relative-distance fit; final release requires freeze. Target 2026-12-05 20:00 Asia/Shanghai.',
'S9':'36 archived SS5 summaries included; quarterly current coverage and strict-non-overlap contrasts await final reconciliation and freeze. Target 2026-12-05 20:00 Asia/Shanghai.'}
# Descriptor fields stay literal. Measured scores/support, row-formatted outcomes and unknown numeric fields are masked.
KEEP={'seed','matched_seed','seeds','n_seed_runs','rank','position','position1','position0','ECE_bins','bootstrap_reps','rng_seed','percentile','rank_percent'}
CONFIG_PENDING={'epochs_run','terminated_before_epoch_cap','selected_validation_epoch','logged_terminal_global_step','observed_optimizer_steps','ordinal_one_based','release_value_if_all_fits_terminal','selected_checkpoint_ordinal_string','clock_gap'}
OUTCOME=re.compile(r'(value|mean|median|delta|accuracy|macro|harmonic|f1|recall|precision|point|ci95|interval|quantile|score|auc|ap_|_ap$|^ap$|brier|ece$|nll|count|targets|proteins|residues|pairs|units|support|excluded_pct|display_cell|sd_sample|_sd$|p_value|p_exact|holm|candidate_value|filled_value)',re.I)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(block):
 p=Path(block['path']);assert sha(p)==block['sha256'],p
 with p.open() as f:
  reader=csv.DictReader(f,delimiter='\t');fields=reader.fieldnames;r=list(reader)
 pairs=[(i,row) for i,row in enumerate(r,2) if not block['select'] or all(row[k]==v for k,v in block['select'].items())]
 return fields,pairs

def is_number(v):
 try:return math.isfinite(float(v))
 except (ValueError,TypeError):return False

def needs_mask(sheet,field,value):
 if not value or value.lower() in ('nan','na','none','null','pending','not_applicable'):return False
 if field in KEEP or field=='source_row' or any(w in field.lower() for w in ('path','sha256','sha_256','configuration','config_json')):return False
 if sheet=='S1':return field in CONFIG_PENDING or ('step' in field or 'epoch' in field) and is_number(value)
 return bool(OUTCOME.search(field)) or is_number(value)

def heading(field):
 if field in ('max_length','min_length','length','sequence_length'):return field+' (residues)'
 if 'pct' in field:return field+' (%)'
 if field in ('value','mean','delta') or re.search(r'accuracy|f1|_ap$|^ap$',field):return field+' (dimensionless; see metric)'
 return field

def run(output):
 wb=Workbook();wb.remove(wb.active);wb.properties.created=wb.properties.modified=datetime.datetime(2026,11,29)
 manifest={'status':'PREFREEZE_PLACEHOLDER_WORKBOOK_AWAITING_CLAUDE','workbook':str(output),'sources_manifest_sha256':sha(REVIEW/'table_sources.json'),'sheets':{},'token_scope':'Workbook-local tokens, not manuscript placeholder registry; each token binds sheet/block/TSV line/column. No frozen fill is authorized.'}
 for sheet,blocks in SOURCES.items():
  if sheet not in PENDING:continue
  ws=wb.create_sheet(sheet);prepared=[];templates=set();tokens=0
  for bi,block in enumerate(blocks,1):
   fields,rr=read(block);prepared.append((bi,block,fields,rr))
   for rowno,row in rr:
    for field,v in row.items():
     if needs_mask(sheet,field,v):templates.add('{{'+sheet+'_B'+str(bi)+'_R<source_row>_'+re.sub('[^A-Za-z0-9]','_',field).upper()+'}}')
  comments=[f"# source: {b['path']} | sha256: {b['sha256']} | generated: 2026-11-29 | scope: {b['scope']}" for b in blocks]
  ws.append(comments+['# tokens: '+', '.join(sorted(templates)),'# status: PREFREEZE; local token templates bind source row. PENDING is not a scientific zero.'])
  for c in ws[1]:c.fill=PatternFill('solid',fgColor='E7E6E6');c.alignment=Alignment(wrap_text=True,vertical='top');c.font=Font(size=9)
  ws.row_dimensions[1].height=65;info={'blocks':[],'pending':PENDING[sheet]}
  for bi,block,fields,rr in prepared:
   ws.append([f"Block {bi}: {Path(block['path']).name} | {block['scope']}"])
   headers=['source_row','data_status']+[heading(x) for x in fields];ws.append(headers);header_row=ws._current_row
   for c in ws[header_row]:c.fill=PatternFill('solid',fgColor='D9E7F3');c.font=Font(bold=True,size=9);c.alignment=Alignment(wrap_text=True,vertical='top')
   for rowno,row in rr:
    vals=[rowno,'PREFREEZE_PLACEHOLDERS']
    for field,v in row.items():
     if needs_mask(sheet,field,v):
      v='{{'+sheet+'_B'+str(bi)+'_R'+str(rowno)+'_'+re.sub('[^A-Za-z0-9]','_',field).upper()+'}}';tokens+=1
     elif is_number(v) and field not in ('seed','matched_seed','seeds') and 'sha' not in field and not field.endswith('_json'):
      value=float(v);v=int(value) if value.is_integer() and abs(value)<1e15 else value
     vals.append(v if v!='' else None)
    ws.append(vals)
    for c in (ws.cell(ws._current_row,j) for j in range(1,len(vals)+1)):
     c.font=Font(size=9);c.alignment=Alignment(vertical='top',horizontal='right' if isinstance(c.value,(int,float)) else 'left')
     if isinstance(c.value,float):c.number_format='0.0000' if sheet!='S1' else '0.000'
     if isinstance(c.value,str):assert len(c.value)<=32767; c.data_type='s'
   info['blocks'].append({'source':block,'source_columns':fields,'header_row':header_row,'headers':headers,'rows':len(rr),'first_data_row':header_row+1,'last_data_row':ws._current_row})
   ws.append([])
  ws.append(['PENDING: '+PENDING[sheet]])
  ws.cell(ws._current_row,1).font=Font(bold=True,color='9C0006',size=10)
  ws.freeze_panes='C4';ws.sheet_view.zoomScale=80;ws.print_options.horizontalCentered=False
  ws.sheet_properties.pageSetUpPr.fitToPage=True;ws.page_setup.orientation='landscape';ws.page_setup.paperSize=ws.PAPERSIZE_A3;ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0
  for col in range(1,ws.max_column+1):ws.column_dimensions[get_column_letter(col)].width=18 if col>2 else 24
  info.update(total_rows=ws._current_row,total_columns=ws.max_column,placeholder_cells=tokens);manifest['sheets'][sheet]=info
 output.parent.mkdir(parents=True,exist_ok=True);wb.save(output);manifest['sha256']=sha(output)
 output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
 print(json.dumps({k:{'rows':v['total_rows'],'blocks':len(v['blocks']),'placeholders':v['placeholder_cells']} for k,v in manifest['sheets'].items()}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
