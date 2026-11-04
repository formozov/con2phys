# con2phys

Q13 compares neural dimensionality across the three recorded brain areas during
`[stim_start, outcome)`. Start with [Q13.ipynb](Q13.ipynb) for the executed analysis
and [the report](q13_results/report.md) for methods, estimates and limitations.

Reproduce from the local dataset:

```powershell
python q13_analysis.py --data C:\Users\Admin\Documents\Barcelona_Hackathon\dataset
python build_q13_site.py
python build_q13_notebook.py
```

Open `q13_site/dist/index.html` for the offline interactive plot explorer.
Generated tables, figures and webpage assets are excluded from Git; the notebook,
analysis code, webpage template, builders and report are retained.

The larger-population extension in `q13_population.py` adds matching to each
mouse's minimum area count, PR(N) curves through all recorded neurons, and
all-neuron covariance-moment estimates at reference sizes 5/10/20/30. Model
extrapolations and disjoint-neuron validation errors are explicitly reported.
All four bin widths are retained. The five-neuron analysis remains the original
primary comparison; the extensions are exploratory.

Scientific checks: `python -m unittest test_q13_analysis.py`. Optional browser
checks: `python test_q13_site.py` (local Chrome and `websocket-client` required).
The analysis requires NumPy, pandas, SciPy, Matplotlib and threadpoolctl; notebook
and webpage generation also require nbformat, nbclient, jupyter-client, ipykernel
and Plotly. Exact analysis versions and input hashes are saved with the results.
