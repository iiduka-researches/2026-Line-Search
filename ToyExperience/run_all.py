"""Run the circle conditions and generate figures. Results stay under results/."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=200)
    parser.add_argument('--iterations', type=int, default=100_000)
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args()
    if args.runs < 1 or args.iterations < 1:
        parser.error('runs and iterations must be positive')
    output = ROOT / 'results'
    output.mkdir(exist_ok=True)
    for name in ['ls', 'nols', 'zero', 'geo', 'prev', 'winc', 'winc2']:
        env = dict(os.environ, SIG='0.1', CX='1.05',
                   AMIN='0.01' if name == 'winc2' else '0.0001' if name == 'winc' else '0',
                   ABAR='0.2' if name.startswith('winc') else '0.5', WIN='0')
        subprocess.run([sys.executable, str(ROOT / 'grid_conf.py'),
                        'winc' if name == 'winc2' else name,
                        str(args.runs), str(args.iterations), str(output / f'c105_{name}.json')],
                       env=env, check=True)
    if not args.skip_plots:
        subprocess.run([sys.executable, str(ROOT / 'plot_conf_cases.py'), 'D'], cwd=output, check=True)
        subprocess.run([sys.executable, str(ROOT / 'plot_circle_sketch.py')], cwd=output, check=True)


if __name__ == '__main__':
    main()
