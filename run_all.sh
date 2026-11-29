#!/usr/bin/env bash
# ============================================================================
# Revision experiments - bioengineering-4628435
# Edit the five paths below ONCE, then run the steps in order.
# Every step is resumable: re-running a step skips finished runs and resumes
# interrupted continual-learning runs from their last completed stage.
# ============================================================================
set -e
BREAKHIS=/path/to/BreaKHis_v1            # folder that contains the SOB_*.png files (any depth)
BACH=/path/to/ICIAR2018_BACH_Challenge   # folder that contains Photos/{Normal,Benign,InSitu,Invasive}/*.tif
POC=/path/to/HistoPoC                    # HistoPoC images: <root>/{train,test}/<class>/*  (or <root>/<class>/*)
SPLIT_CSV=""                             # optional: your archived patient split (columns: patient,fold[,val_in_fold0..4])
GPUS=0,1,2,3                             # GPU ids
PER_GPU=2                                # parallel runs per GPU
WORKERS=8                                # data-loader workers per run

PY="python revision_experiments.py"
STEP=${1:-help}

case $STEP in
  install)  pip install -r requirements.txt ;;
  prepare)  if [ -n "$SPLIT_CSV" ]; then $PY prepare --breakhis_root $BREAKHIS --split_csv $SPLIT_CSV;
            else $PY prepare --breakhis_root $BREAKHIS; fi ;;
  smoke)    $PY run --group components --smoke --gpus $GPUS --per_gpu 1 --workers $WORKERS --results results_smoke
            $PY run --group cl_main --smoke --limit 1 --gpus $GPUS --per_gpu 1 --workers $WORKERS --results results_smoke ;;
  components|vqc|backbones|preproc|kd_sens|selection|cl_main|cl_sens)
            $PY run --group $STEP --gpus $GPUS --per_gpu $PER_GPU --workers $WORKERS 2>&1 | tee -a logs_$STEP.txt ;;
  histopoc) [ -f work_poc/index.csv ] || $PY prepare_folder --root $POC --work work_poc
            $PY run --group histopoc --work_folder work_poc --gpus $GPUS --per_gpu $PER_GPU --workers $WORKERS 2>&1 | tee -a logs_histopoc.txt ;;
  noise)    $PY noise --workers $WORKERS 2>&1 | tee -a logs_noise.txt ;;           # needs: components
  bach)     $PY bach --bach_root $BACH 2>&1 | tee -a logs_bach.txt ;;              # needs: components
  complexity) $PY complexity 2>&1 | tee -a logs_complexity.txt ;;
  figures)  $PY figures ;;
  analyze)  $PY analyze ;;
  *) echo "usage: bash run_all.sh {install|prepare|smoke|components|kd_sens|vqc|backbones|preproc|selection|cl_main|cl_sens|histopoc|noise|bach|complexity|figures|analyze}" ;;
esac
