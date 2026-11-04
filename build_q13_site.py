"""Build the offline, interactive Q13 report from the exported analysis tables."""
from pathlib import Path
import json
import shutil
import pandas as pd
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'q13_results'
DIST = ROOT/'q13_site/dist'


def records(frame):
    return json.loads(frame.to_json(orient='records'))


def build():
    DIST.mkdir(parents=True, exist_ok=True)
    tables = {name: pd.read_csv(OUT/(name+'.csv'), dtype={'n_setting':str})
              for name in ['area_summary','paired_comparisons','per_mouse','recording_qc','bin_qc',
                           'population_curves','population_curve_summary','model_curves','model_per_mouse',
                           'model_area_summary','model_paired_comparisons','model_validation_summary','model_moments']}
    spectra = pd.read_csv(OUT/'eigenspectra.csv').groupby(['mouse','area','pc'], as_index=False).fraction.mean()
    qc = pd.read_csv(OUT/'trial_qc.csv')
    intervals = qc.loc[qc.primary_keep]
    payload = {name: records(frame) for name,frame in tables.items()}
    payload['spectra'] = records(spectra)
    payload['durations'] = {c: intervals[c].tolist() for c in ['foreperiod_s','stimulus_to_outcome_s','post_outcome_s']}
    payload['config'] = json.loads((OUT/'configuration.json').read_text(encoding='utf-8'))
    payload['qc'] = dict(total=len(qc), primary=int(qc.primary_keep.sum()), uncapped=int(qc.uncapped_keep.sum()),
                         status=qc.status.value_counts().to_dict())
    html = (ROOT/'q13_web.html').read_text(encoding='utf-8')
    html = html.replace('/*__PLOTLY__*/', get_plotlyjs())
    html = html.replace('/*__DATA__*/', json.dumps(payload, separators=(',',':')).replace('</',r'<\/'))
    (DIST/'index.html').write_text(html, encoding='utf-8')
    downloads = DIST/'downloads'
    downloads.mkdir(exist_ok=True)
    for path in OUT.iterdir():
        if path.suffix in ['.csv','.json','.md','.png']:
            shutil.copy2(path, downloads/path.name)
    for name in ['Q13.ipynb','q13_analysis.py','q13_population.py','test_q13_analysis.py','build_q13_notebook.py','build_q13_site.py']:
        if (ROOT/name).exists():
            shutil.copy2(ROOT/name, downloads/name)
    print(DIST/'index.html')


if __name__ == '__main__':
    build()
