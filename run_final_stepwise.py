"""Execute final notebooks in fresh Python kernels with saved outputs."""
from pathlib import Path
import os
import sys
import json
import time
import argparse
import concurrent.futures
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / 'final'
RUNTIME = FINAL / '_execution'
RUNTIME.mkdir(exist_ok=True)
os.environ['JUPYTER_RUNTIME_DIR'] = str(RUNTIME / 'runtime')
os.environ['IPYTHONDIR'] = str(RUNTIME / 'ipython')
os.environ['MPLBACKEND'] = 'Agg'
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'
spec_dir = RUNTIME / 'kernels' / 'final-python'
spec_dir.mkdir(parents=True, exist_ok=True)
(spec_dir / 'kernel.json').write_text(json.dumps({
    'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
    'display_name': 'Final analysis Python', 'language': 'python'
}), encoding='utf-8')


def execute(name, resume_q15=False):
    path = FINAL / name
    notebook = nbformat.read(path, as_version=4)
    manager = KernelManager(kernel_name='final-python',
                            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(spec_dir.parent)]))
    started = time.time()
    log = RUNTIME / (path.stem + '.log')
    log.write_text(f'Started {path.name}\n', encoding='utf-8')

    def on_cell_complete(cell, cell_index, **kwargs):
        with log.open('a', encoding='utf-8') as stream:
            stream.write(f'Cell {cell_index}: {time.time()-started:.1f}s\n')

    working = notebook
    selected_indices = None
    if resume_q15 and name == 'Q15.ipynb':
        selected_indices = [i for i,c in enumerate(notebook.cells) if i != 2]
        working = nbformat.v4.new_notebook(cells=[notebook.cells[i] for i in selected_indices], metadata=notebook.metadata)
    client = NotebookClient(working, km=manager, timeout=14400, allow_errors=False,
                            resources={'metadata': {'path': str(ROOT)}},
                            on_cell_complete=on_cell_complete, store_widget_state=False)
    try:
        client.execute(cwd=str(ROOT))
        result = {'notebook': name, 'status': 'ok', 'elapsed_s': time.time()-started}
    except Exception as error:
        result = {'notebook': name, 'status': 'error', 'elapsed_s': time.time()-started, 'error': str(error)}
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    if selected_indices is not None:
        for i,cell in zip(selected_indices,working.cells):
            notebook.cells[i] = cell
        result['raw_scan_reused'] = True
    nbformat.write(notebook, path)
    (RUNTIME / (path.stem + '.json')).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k != 'error'}), flush=True)
    if result['status'] == 'error':
        print(result['error'][-2500:], flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('notebooks', nargs='+')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--resume-q15', action='store_true', help='Reuse Q15 metrics from its already completed raw scan; input hashes are rechecked by the notebook.')
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(execute, args.notebooks, [args.resume_q15]*len(args.notebooks)))
    sys.exit(int(any(r['status'] != 'ok' for r in results)))
