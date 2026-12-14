# Results

Outputs of the notebooks and scripts are written here. This folder is empty in the repository except for this file.

Expected content after a full run:

- `sonuclar_<MODEL>_<MODE>_5fold/`: per-fold classification reports, confusion matrices, ROC curves, and training histories (MODE = WOA, random, or default).
- `mcnemar_tahminler/pred_<MODEL>_<MODE>.csv`: pooled out-of-fold predictions of all 531 patients (fold, file path, true and predicted label, class probabilities). Remove or anonymize the file path column before sharing.
- `summary_statistics.json`, `fig_training_curves.png`, `fig_confusion_matrices.png`: outputs of `scripts/04_statistics.py` and `scripts/05_figures.py`.
