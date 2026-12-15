"""Build the r17 workbook from 44 public TSV blocks and data-free OOXML layouts."""
import argparse, csv, gzip, hashlib, json, re, zipfile
from xml.sax.saxutils import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = Path(__file__).with_name('workbook_layout')
CELL = re.compile(r'(<c r="([A-Z]+\d+)"[^>]*><is><t(?: xml:space="preserve")?>)(</t></is></c>)')
def sha(b):
    return hashlib.sha256(b).hexdigest()

def col(n):
    return (col((n-1)//26) if n>26 else '') + chr(65+(n-1)%26)

def populate(xml, blocks):
    values = {}
    for item in blocks:
        path = (ROOT/item['path']).resolve()
        assert path.is_relative_to(ROOT) and sha(path.read_bytes()) == item['sha256'], path
        if 'note' in item:
            values['B'+str(item['title_row'])] = item['note']
        start = item['title_row']
        values['A'+str(start)] = item['label']+' | '+item['scope']
        values['C'+str(start)] = item['original_source_sha256']
        with path.open(encoding='utf8', newline='') as file:
            rows = list(csv.reader(file, delimiter='\t'))
        assert len(rows) == item['rows']+1 and len(set(rows[0])) == item['columns']
        for i, row in enumerate(rows, start+1):
            assert len(row) == item['columns'], (path, i)
            for j, value in enumerate(row, 1):
                if value:
                    address = col(j)+str(i)
                    assert address not in values
                    values[address] = value
    def fill(m):
        return m[1]+escape(values.pop(m[2]))+m[3]
    result = CELL.sub(fill, xml.decode('utf8')).encode('utf8')
    assert not values, list(values)[:5]
    return result

def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    groups = json.loads((ROOT/'tables/supplementary/table_sources.json').read_text())
    assert list(groups) == ['S'+str(i) for i in range(1,11)]
    assert sum(map(len,groups.values())) == 44
    parts = json.loads((LAYOUT/'parts.json').read_text())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output,'x') as archive:
        for name,meta in parts.items():
            data = (LAYOUT/meta['layout']).read_bytes()
            assert sha(data) == meta['layout_sha256']
            data = gzip.decompress(data)
            m = re.fullmatch(r'xl/worksheets/sheet(\d+)\.xml', name)
            if m:
                data = populate(data, groups['S'+m[1]])
            assert sha(data) == meta['xml_sha256'], name
            info = zipfile.ZipInfo(name, date_time=(2000,1,1,0,0,0))
            info.create_system = 3
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    print(sha(args.output.read_bytes()),args.output)

if __name__ == '__main__':
    main()
