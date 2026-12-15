"""Independently read all populated cells and block boundaries from an exported workbook."""
from pathlib import Path
import argparse, csv, hashlib, json, re, zipfile
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parents[2]
def sha(data):
    return hashlib.sha256(data).hexdigest()

def check(path):
    if not __debug__:
        raise RuntimeError('Run without -O')
    groups=json.loads((root/'tables/supplementary/table_sources.json').read_text())
    count=blocks=records=0
    with zipfile.ZipFile(path) as z:
        tabs=ET.fromstring(z.read('xl/workbook.xml')).findall('.//{*}sheet')
        assert [x.get('name') for x in tabs]==[f'S{i}' for i in range(1,11)]
        for i,node in enumerate(tabs,1):
            cells={}
            for _,c in ET.iterparse(z.open(f'xl/worksheets/sheet{i}.xml')):
                if not c.tag.endswith('}c'):
                    continue
                assert c.get('t')=='inlineStr' and c.find('{*}f') is None
                val=''.join(c.itertext())
                assert 'PREFREEZE_PLACEHOLDERS' not in val and '{{' not in val, c.attrib
                letters,number=re.fullmatch(r'([A-Z]+)(\d+)',c.get('r')).groups()
                col=0
                for letter in letters:
                    col=26*col+ord(letter)-64
                key=(int(number),col)
                assert key not in cells
                cells[key]=val
                c.clear()
            count+=len(cells)
            assert cells.pop((1,1))=='Sources and row-level scope are identified at each block.'
            for meta in groups[node.get('name')]:
                blocks+=1
                if 'note' in meta:
                    assert cells.pop((meta['title_row'],2)) == meta['note']
                n=meta['title_row']
                assert cells.pop((n,1))==meta['label']+' | '+meta['scope']
                assert cells.pop((n,3))==meta['original_source_sha256']
                path_tsv=(root/meta['path']).resolve()
                assert path_tsv.is_relative_to(root) and sha(path_tsv.read_bytes())==meta['sha256']
                with path_tsv.open(encoding='utf8', newline='') as fp:
                    for idx,row in enumerate(csv.reader(fp,delimiter='\t')):
                        assert len(row)==meta['columns']
                        if idx==0:
                            assert len(row)==len(set(row))
                        for j,x in enumerate(row,1):
                            assert cells.pop((n+idx+1,j),'')==x,(i,n+idx+1,j)
                    assert idx==meta['rows']
                    records+=idx
            assert not cells, list(cells)[:3]
    assert (blocks,records,count)==(44,24831,439041)
    print(json.dumps(dict(sheets=10,blocks=blocks,records=records,cells=count,placeholders=0,sha256=sha(path.read_bytes()))))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook',type=Path)
    check(parser.parse_args().workbook)
