# Final questionnaire notebooks

Open [00_Verification.ipynb](00_Verification.ipynb) for the input audit, question-by-question comparisons, execution checks and numerical cross-checks. [Q1.ipynb](Q1.ipynb) through [Q15.ipynb](Q15.ipynb) contain the scientific analyses, displayed estimates, figures, statistical tests and comparisons with the filled form fields in `Formozov_questionnaire_final_optimized.pdf`.

| Notebook | Question |
|---|---|
| [Q1](Q1.ipynb) | Lowest firing rate |
| [Q2](Q2.ipynb) | Highest 1–100 Hz LFP power |
| [Q3](Q3.ipynb) | Ripple candidates and confirmed-SWR limitations |
| [Q4](Q4.ipynb) | Within-area STTC at ±100 ms |
| [Q5](Q5.ipynb) | Undirected coherence |
| [Q6](Q6.ipynb) | Directed spikes-to-LFP connectivity |
| [Q7](Q7.ipynb) | Putative fast-spiking fraction |
| [Q8](Q8.ipynb) | Within-area 4–10 Hz phase locking |
| [Q9](Q9.ipynb) | Relative-excitation spectral proxy |
| [Q10](Q10.ipynb) | Baseline intrinsic timescale |
| [Q11](Q11.ipynb) | Variable A decoding by area |
| [Q12](Q12.ipynb) | Variable C decoding by trial phase |
| [Q13](Q13.ipynb) | Stimulus-to-outcome dimensionality |
| [Q14](Q14.ipynb) | Full-recording modularity |
| [Q15](Q15.ipynb) | Stimulus-to-end MSE and LZ78 |

Every analysis uses linear Python statements and loops. The notebooks define no functions, lambdas or classes and import no repository analysis modules. Library routines remain ordinary library calls. The build and execution scripts in the repository root are optional utilities; the notebooks do not depend on them.

Run the notebooks with Python 3.13 and the packages in `requirements.txt`. The default data directory is `C:\Users\Admin\Documents\Barcelona_Hackathon\dataset`. Set `CON2PHYS_DATA` before starting Jupyter to use another location. Start Jupyter in either the repository root or `final/`, then select **Restart Kernel and Run All**. Run the verification notebook again after all 15 question notebooks complete.

Each question notebook recomputes its primary estimates from the local inputs. Q1 and Q4 use the original compiled spike table; the verification notebook checks its spike counts and area assignments against the raw files. Other questions read the original per-recording arrays. The LFP sampling-rate assumption is 500 Hz. Numeric area IDs remain anonymous.

Primary results always use the current raw inputs. Q5, Q6 and Q15 also show a separately labeled historical-cohort analysis because their older source runs excluded the former duplicate LFP group 11/12. The current mouse-12 LFP files differ from those older files. Historical sensitivities do not overwrite the primary comparisons. The Q6 and Q10 notebooks distinguish the questionnaire's descriptive choice from a claim supported across all alternatives and by the required diagnostics.

The user requested automatic selection of the recommended choices without clarification questions. The verification report now records a recommended answer and rationale for every scientific question, plus an [automatic decision log](results/automatic_decisions.csv). Use the current-input inference choices: Q6 and Q10 receive option 4 (insufficient evidence for a unique answer), while their descriptive leaders remain documented. Existing subjective participant ratings are preserved.

CSV/JSON exports in `results/` supplement the embedded notebook outputs. Previous versions of the five existing final notebooks are preserved locally in `_previous_notebooks/`. Pages 16–18 of the questionnaire ask subjective participant ratings; these are retained in the PDF form audit and are not treated as scientifically verifiable answers.

To rebuild or batch-execute from the repository root:

```powershell
python build_final_stepwise.py
python run_final_stepwise.py Q1.ipynb Q2.ipynb Q3.ipynb Q4.ipynb Q5.ipynb Q6.ipynb Q7.ipynb Q8.ipynb Q9.ipynb Q10.ipynb Q11.ipynb Q12.ipynb Q13.ipynb Q14.ipynb Q15.ipynb --workers 3
python run_final_stepwise.py 00_Verification.ipynb --workers 1
```

The builder verifies that generated analysis cells contain no custom definitions. The execution helper uses a fresh kernel for each notebook and records failures rather than treating them as completed results.

Q15's explicit LZ78 loops make its complete raw scan slower than the other notebooks. Its aggregation cell also supports restarting from its own saved raw metrics, after checking every LFP/trial hash against the input audit. The optional execution-helper flag `--resume-q15` uses that path; a normal **Run All** recomputes the raw scan.
