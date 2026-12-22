# Quantum-Kernel vs Classical SVM for Phishing Website Detection

## Research question

On four fixed UCI website features, does a simulated quantum-kernel SVM perform better than a classical RBF-SVM, and what is the runtime trade-off?

This repository is a reproducible minor-project prototype. It does not claim an advantage on real quantum hardware.

## Scope

- Dataset: UCI Phishing Websites dataset, 11,055 rows and 30 features.
- Full dataset: inspected for shape, class balance, and missing values.
- Model comparison: a stratified 1,000-row sample.
- Features: `url_length`, `having_at_symbol`, `prefix_suffix`, `sslfinal_state`.
- Validation: 5-fold stratified cross-validation.
- Robustness: repeated with seeds 42, 43, and 44.
- Quantum implementation: exact statevector simulation in Qiskit.

The quantum model was not run on all 11,055 rows. The 1,000-row sample keeps the prototype computationally manageable and makes the paired comparison practical.

## Environment

From the project folder:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

## Run the experiment

```cmd
python src\inspect_data.py
python src\classical_baseline.py
python src\quantum_model.py
python src\multi_seed_comparison.py
python src\final_report_analysis.py
```

`final_report_analysis.py` assumes the multi-seed CSV files already exist under `outputs/`.

## Generate plots

```cmd
python src\plot_baseline.py
python src\plot_comparison.py
python src\plot_multi_seed.py
```

## Main results

Across 15 paired seed/fold runs:

| Metric | Classical RBF-SVM | Quantum-kernel SVM |
|---|---:|---:|
| Precision | 0.9178 +/- 0.0204 | 0.9011 +/- 0.0206 |
| Recall | 0.8781 +/- 0.0255 | 0.8804 +/- 0.0243 |
| F1 | 0.8973 +/- 0.0164 | 0.8903 +/- 0.0156 |
| ROC-AUC | 0.9211 +/- 0.0128 | 0.9121 +/- 0.0261 |
| Runtime per fold | 0.0272 +/- 0.0036 s | 2.0289 +/- 0.1219 s |

The quantum simulation was approximately 75 times slower than the classical model in this run. The classical model had a slightly higher mean F1 and ROC-AUC, while recall was nearly identical.

## Interpretation and limitations

- These results apply only to the selected 1,000-row sample, four features, feature map, preprocessing, and simulator.
- The quantum-kernel method was executed on a classical computer by exact statevector simulation.
- A statevector simulation is not evidence of performance or advantage on real quantum hardware.
- A small project dataset, class balance, feature selection, and hyperparameters can influence the result.
- The reported standard deviation describes variation across seed/fold runs; it is not a confidence interval.
- Wilcoxon paired tests summarize the observed paired differences but do not establish broader generalization.

## Reproducibility rules

- The 1,000-row sample is selected once with a fixed random seed.
- Both models use the same stratified cross-validation splits.
- Feature scaling is fitted within each training fold.
- Both models use the same target encoding: legitimate = 0 and phishing = 1.
- Runtime includes model fitting and test-time prediction for the reported component, so comparisons should be repeated on the same machine.

## Generated outputs

The `outputs/` directory contains fold results, summaries, paired differences, plots, and optional confusion-matrix files. Downloaded data and generated outputs are intentionally ignored by Git.
