# Hybrid Quantum–CNN Classification of Breast Cancer Histopathology Images

Code and result tables for the manuscript *"Hybrid Quantum–CNN Classification of Breast Cancer Histopathology Images with Replay and Knowledge Distillation: A Controlled Image-Level and Leakage-Free Patient-Level Evaluation of Magnification-Incremental Learning"* (Manzoor, Amin, Hussain, Ali, Zafar; MDPI *Bioengineering*, manuscript bioengineering-4628435).

Everything is in one file, `revision_experiments.py`. It covers data preparation with patient identifiers and duplicate removal, the hybrid model with its exact state-vector VQC simulator, distillation, the continual-learning methods, all ablations, the external tests, and the statistics behind every table. `run_all.sh` runs it step by step.

## 1. Installation

```bash
conda create -n hqcnn python=3.11 -y && conda activate hqcnn
pip install -r requirements.txt          # PyTorch >= 2.3 with CUDA
```

## 2. Data

| Dataset | Source | Expected layout |
|---|---|---|
| BreaKHis v1 | Spanhol et al., 2016 | any folder tree containing `SOB_*.png` |
| BACH (ICIAR 2018) | Aresta et al., 2019 | `<root>/**/{Normal,Benign,InSitu,Invasive}/*.tif` |
| HistoPoC | Mahmood et al., Diagnostics 2024; public release on Kaggle (`tahirlee/histopoc-histopathology-dataset`) | `<root>/{Train,Test}/<class>/*` (an extra nested `Train/` or `Test/` level is also accepted) |

Edit the paths at the top of `run_all.sh` / `run_all.ps1`.

**Curation.** BreaKHis: patient identifiers are parsed from the file names, and pixel-identical images are removed (125 groups; 123 of them are the DC/LC copies of patient 14-13412), leaving 7784 images of 81 patients. HistoPoC: identical files are detected by MD5; all copies of images that occur under more than one class label are removed (294 groups, 588 files), and one copy of every other duplicate is kept (the test copy if a duplicate occurs in both sets), leaving 4969 images (3611 training, 1358 test) without overlap between the sets. The patient split is written to `work/patient_split.csv`.

## 3. Reproduce

Linux: `bash run_all.sh <step>`. Windows PowerShell: `.\run_all.ps1 <step>` (same step names; edit the paths at the top of the script first).

```bash
bash run_all.sh prepare      # patient IDs from file names, MD5 de-duplication, 5-fold patient split, image cache
bash run_all.sh smoke        # 3-minute check of the installation
bash run_all.sh components   # teacher, hybrid/classical heads, controls, KD (per magnification)
bash run_all.sh kd_sens      # distillation alpha/T sensitivity
bash run_all.sh vqc          # circuit ablation (qubits, depth, RY+RZ, data re-uploading)
bash run_all.sh backbones    # DenseNet-121, EfficientNet-B0, MobileNetV3, ConvNeXt-T, Swin-T, ViT-B/16, ResNet-18/50
bash run_all.sh preproc      # resizing strategy (squash / aspect-preserving / native tiles) and stain processing
bash run_all.sh selection    # first-round configuration for the nested selection analysis
bash run_all.sh cl_main      # joint, fine-tuning, LwF, EWC (grid), ER, DER++ (grid), ER+KD (quantum/classical)
bash run_all.sh cl_sens      # replay memory size, temperature, replay and distillation weights
bash run_all.sh histopoc     # second histopathology task
bash run_all.sh noise        # finite shots, depolarising noise, readout error for the trained VQC heads
bash run_all.sh bach         # cross-dataset test: physical field-of-view matching x stain normalisation x label subsets (implemented; not run for the revised manuscript)
bash run_all.sh complexity   # parameters, FLOPs, latency, memory
bash run_all.sh figures      # example images, preprocessing stages
bash run_all.sh analyze      # all tables -> results/tables/*.csv and *.md
```

Each run writes `results/<group>/<run>/` with `spec.json`, `log.txt` (one line per epoch), `best.pt`, `test_preds.csv`, `metrics.json` and `done.json`. If a step is interrupted, run the same command again: finished runs are skipped, and continual-learning runs resume from their last completed stage.

The result tables reported in the revised manuscript (`*.csv` and `*.md`, a copy of `results/tables/`) are in the top level of this repository.

Useful options for `run`: `--gpus 0,1,2,3`, `--per_gpu 2`, `--only task=eight,mag=40`, `--limit N`, `--cfg '{"max_epochs":1}'`.

## 4. Protocol (as in the paper)

* Patient-level five-fold cross-validation stratified by subtype. One partition is shared by all magnifications, tasks and models. About 15 % of the training patients of each subtype are used for validation.
* Disjointness of training, validation and test sets is asserted by patient ID and by MD5 hash before every run.
* AdamW, learning rates 1e-4 (backbone) and 1e-3 (head), weight decay 1e-4, batch size 32, at most 40 epochs. The learning rate is halved after 3 epochs without improvement; training stops early after 10 such epochs, but not before epoch 10.
* The checkpoint with the highest validation balanced accuracy is kept. The backbone runs in bf16, the head in fp32.
* VQC: 8 qubits, R_Y angle encoding, 2 layers of a CNOT chain followed by R_Y rotations, Pauli-Z read-out. It is simulated exactly as a state vector; the simulator is verified against dense matrix products to within 1e-6.

## 5. Citation

Please cite the article. The archived version of the code is also on Zenodo: https://doi.org/10.5281/zenodo.23032529
