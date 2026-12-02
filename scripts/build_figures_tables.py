"""Regenerate the archived-result figures, tables and numerical macros of the paper.

Kept under its original name so that the documented one-line route still works.  Since version
5.3.0 the work is done by two scripts that share ``paper_data.py`` and ``figstyle.py``:

    build_tables.py    numerical macros (manuscript/generated/numbers.tex), Table 1 of the article,
                       the tables of the Supplementary Information and the summary CSV files
    build_figures.py   Figures 1-6 of the article and the Supplementary Figures, with their data

Usage: python scripts/build_figures_tables.py            (everything)
       python scripts/build_figures.py --only fig2,fig5   (selected figures)
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == '__main__':
    for script in ('build_tables.py', 'build_figures.py'):
        print('==>', script, flush=True)
        subprocess.run([sys.executable, str(HERE / script)], check=True)
