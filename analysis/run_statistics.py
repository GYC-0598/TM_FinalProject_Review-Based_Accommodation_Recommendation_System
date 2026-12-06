"""Run both experiments and generate figures without modifying Text Mining outputs."""
import argparse
from pathlib import Path
import subprocess
import sys
from statistics_common import INPUT, OUTPUT, BOOTSTRAP, SEED


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=INPUT)
    p.add_argument('--output-root',type=Path,default=OUTPUT)
    p.add_argument('--bootstrap',type=int,default=BOOTSTRAP)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--sensitivity',action='store_true',help='Run optional experiment 2 extensions')
    p.add_argument('--skip-plots',action='store_true',help='Only produce statistical tables')
    args=p.parse_args(); here=Path(__file__).resolve().parent
    for i in [1,2]:
        dest=args.output_root/f'experiment_{i}'
        cmd=[sys.executable,str(here/f'experiment_{i}.py'),'--input-dir',str(args.input_dir),'--output-dir',str(dest),'--bootstrap',str(args.bootstrap),'--seed',str(args.seed)]
        if i==2 and args.sensitivity: cmd.append('--sensitivity')
        print(f'Running experiment {i}',flush=True); subprocess.run(cmd,check=True)
        if not args.skip_plots:
            cmd=[sys.executable,str(here/f'plot_experiment_{i}.py'),'--output-dir',str(dest)]
            if i==2 and args.sensitivity: cmd.append('--sensitivity')
            subprocess.run(cmd,check=True)
    print(f'All results: {args.output_root}')

if __name__=='__main__': main()
