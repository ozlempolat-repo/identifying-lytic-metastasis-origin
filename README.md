# Identifying Primary Tumor Origins in Lytic Spinal Metastases

Code for the paper **"Identifying Primary Tumor Origins in Lytic Spinal Metastases: A Deep Learning Approach with Whale Optimization on CT Scans"** (under review).

The code classifies the primary tumor origin (bladder, breast, lung, prostate, stomach) of lytic spinal metastases from a single sagittal CT slice per patient (531 patients). Four ImageNet-pretrained backbones (DenseNet121, InceptionResNetV2, InceptionV3, ResNet152V2) are topped with a fully connected head whose hyperparameters are tuned with the Whale Optimization Algorithm (WOA). The WOA heads are compared with random search and a default head under stratified five-fold cross-validation.

> **Data are not included.** The CT images cannot be shared because of patient privacy (see [`data/README.md`](data/README.md)).

## Repository structure

```
notebooks/
  01_woa_search_initial_split.ipynb   WOA search (custom WOA sampler on Optuna) on the initial 80/20 split
  02_random_default_5fold.ipynb       Random-search and default-head baselines, five-fold CV
  03_woa_5fold.ipynb                  WOA-optimized heads, five-fold CV
scripts/
  04_statistics.py                    Pooled metrics, Wilson/Hanley-McNeil CIs, McNemar + Holm
  05_figures.py                       Training curves and aggregated confusion matrices
data/                                 Place the images here (not distributed)
results/                              Outputs of the notebooks and scripts
```

## Order of execution

1. `01_woa_search_initial_split.ipynb`: runs the WOA search for each backbone. Its objective is the accuracy on the hold-out 20% split of the initial experiment (see the paper's Limitations). The best configurations are listed in Table 1 of the paper.
2. `02_random_default_5fold.ipynb` and `03_woa_5fold.ipynb`: set `MODEL_NAME` at the top of the notebook (and `SEARCH_MODE = "random"` or `"default"` in notebook 02), then run it for each backbone. Each run writes per-fold reports, training histories, and pooled predictions (`results/sonuclar_<MODEL>_<MODE>_5fold/`, `results/mcnemar_tahminler/pred_<MODEL>_<MODE>.csv`).
3. `scripts/04_statistics.py`: reads the prediction CSVs and writes `results/summary_statistics.json` (Tables 2-5 of the paper).
4. `scripts/05_figures.py`: draws the training-curve and confusion-matrix figures.

Run the scripts from the repository root:

```bash
python scripts/04_statistics.py
python scripts/05_figures.py
```

## Evaluation protocol (summary)

- Stratified five-fold cross-validation, seed 42; one slice per patient, so folds are patient-level; identical folds for all models and strategies.
- Inner validation set: 10% of the training data in each fold (learning-rate scheduling only); no early stopping; final-epoch weights.
- Input 224x224 (DenseNet121, ResNet152V2) or 299x299 (InceptionV3, InceptionResNetV2); batch size 8; 30 epochs; categorical cross-entropy; balanced class weights; all layers fine-tuned.
- Metrics on pooled out-of-fold predictions: accuracy and top-2 accuracy (Wilson 95% CI), macro precision/recall/F1, balanced accuracy, per-class AUC (Hanley-McNeil 95% CI), exact McNemar tests with Holm correction.

## Installation

Python 3.10.16 is used. Create a Python 3.10 environment and install the dependencies:

```bash
pip install -r requirements.txt
```

The experiments were run on a Windows workstation (20-core CPU, 32 GB RAM, NVIDIA RTX 4060 8 GB GPU) with TensorFlow 2.10.1 / Keras 2.10.0, the last TensorFlow release with native GPU support on Windows. A CPU-only installation also works but is much slower.

## Data layout

The notebooks expect the images in class folders under `data/litik_data/` (one image per patient):

```
data/litik_data/
  Bladder Cancer/
  Breast Cancer/
  Lung Cancer/
  Prostate Cancer/
  Stomach Cancer/
```

`01_woa_search_initial_split.ipynb` expects the initial split as `data/litik_dataset/train/` and `data/litik_dataset/test/` with the same class folders.


## License

MIT, see [`LICENSE`](LICENSE).
