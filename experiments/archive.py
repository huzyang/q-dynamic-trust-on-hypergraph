"""Pack just the paper, figures, code and research outputs in a portable ZIP."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def pack(folder, destination):
    manuscript = folder/'work/trust_dynamics.tex'
    text = manuscript.read_text()
    # Retain both derivation modes but omit private working notes in this copy.
    text = '\n'.join(s for s in text.splitlines() if not s.lstrip().startswith('%'))+'\n'
    subprocess.run([sys.executable,'-B','-m','experiments.audit',str(manuscript)],
                   check=True,cwd=ROOT)
    data = {'paper/trust_dynamics.tex':text.encode(),
            'paper/trust_dynamics.pdf':manuscript.with_suffix('.pdf').read_bytes(),
            'README.md':(ROOT/'experiments/ARCHIVE.md').read_bytes()}
    numbers = {'initial_dispersion':'validation/initial','stability':'equilibria/stability',
               'composition':'composition/composition','quartets':'quartets/quartets'}
    figures = set(re.findall(r'\\includegraphics\[[^]]+\]\{([^}]+)\}',text))
    if len(figures)!=6:
        raise ValueError('Expected six manuscript figures')
    for name in sorted(figures):
        fig = folder/'figures'/name
        if not fig.exists():
            fig = folder/'IEEEtrans_template/figures'/name
        blob = fig.read_bytes()
        if fig.stem in numbers:
            if blob!=(ROOT/'outputs'/(numbers[fig.stem]+'.pdf')).read_bytes():
                raise ValueError('Figure mismatch: '+name)
        data['paper/figures/'+name] = blob
    for pat in ('src/*.py','experiments/*.py','experiments/README.md','test/test_*.py',
                'outputs/*/*.csv','outputs/*/*.json'):
        for f in ROOT.glob(pat):
            if f.name in ('test_commit.py','archive.py') or f.name.endswith(('.alignment.json','.collisions.json')):
                continue
            data[str(f.relative_to(ROOT))] = f.read_bytes()
    data['SHA256SUMS'] = ''.join(f'{hashlib.sha256(data[k]).hexdigest()}  {k}\n'
                               for k in sorted(data)).encode()
    with ZipFile(destination,'w',compression=ZIP_DEFLATED,compresslevel=9) as archive:
        for name,payload in sorted(data.items()):
            archive.writestr(name,payload)
    print('Packed',len(data),'entries in',destination)


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('Usage: python3 -B -m experiments.archive PAPER_ROOT DESTINATION.zip')
    pack(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
