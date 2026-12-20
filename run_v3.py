"""Run all branches selected on validation and construct the final scores."""
import json
from pathlib import Path
import subprocess
import sys

def run(*args):
    subprocess.run([sys.executable, *map(str,args)],check=True)

def fit(split,models):
    run('build_v3.py',split)
    if any(name.startswith('lex') for name in models):
        run('lexicon.py',split)
    for name,iterations in models.items():
        args=['model_v3.py',split,name]
        if split=='test':
            args.extend(['--rounds',iterations])
        run(*args)
    run('combine.py',split,*models)

if __name__=='__main__':
    cfg=json.loads(Path('v3_config.json').read_text())
    fit(sys.argv[1],cfg['iterations'])
