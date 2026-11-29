# ============================================================================
# Revision experiments - bioengineering-4628435  (Windows PowerShell version)
# Usage (inside this folder, with the hqcnn conda env active):
#     .\run_all.ps1 <step>
# Edit the paths below ONCE. Every step is resumable: if a window is closed or
# the PC restarts, run the same step again - finished runs are skipped.
# ============================================================================
param([string]$Step = "help")
$ErrorActionPreference = "Continue"

$BREAKHIS = "C:\Users\Hp\Downloads\BreaKHis_v1"          # folder containing the SOB_*.png files (any depth)
$BACH     = "C:\Users\Hp\Downloads\ICIAR2018_BACH_Challenge"  # contains Photos\{Normal,Benign,InSitu,Invasive}\*.tif
$POC      = "C:\Users\Hp\Downloads\HistoPoC"             # {train,test}\<class>\*  or  <class>\*
$SPLIT    = ""                                           # optional archived split CSV (patient,fold[,val_in_fold0..4])
$GPUS     = "0"                                          # one GPU on this PC
$PER_GPU  = 2                                            # parallel runs on the GPU (use 1 if you see CUDA out of memory)
$WORKERS  = 6                                            # data-loader workers per run

$S = "revision_experiments.py"
function Run-Group($g, $perGpu) {
    # wait if another launcher of the same group is already running (prevents two launchers running the same runs)
    while (Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match "run --group $g " }) {
        Write-Host "$(Get-Date -Format HH:mm:ss) another '$g' launcher is running - waiting..."; Start-Sleep 120 }
    python $S run --group $g --gpus $GPUS --per_gpu $perGpu --workers $WORKERS | Tee-Object -FilePath "logs_$g.txt" -Append
}

switch ($Step) {
    "install"    { pip install -r requirements.txt }
    "prepare"    { if ($SPLIT -ne "") { python $S prepare --breakhis_root $BREAKHIS --split_csv $SPLIT }
                   else { python $S prepare --breakhis_root $BREAKHIS } }
    "smoke"      { python $S run --group components --smoke --gpus $GPUS --per_gpu 1 --workers $WORKERS --results results_smoke
                   python $S run --group cl_main --smoke --limit 1 --gpus $GPUS --per_gpu 1 --workers $WORKERS --results results_smoke }
    "components" { Run-Group "components" $PER_GPU }
    "kd_sens"    { Run-Group "kd_sens" $PER_GPU }
    "vqc"        { Run-Group "vqc" $PER_GPU }
    "backbones"  { Run-Group "backbones" 1 }            # ViT/Swin/ConvNeXt need more GPU memory
    "preproc"    { Run-Group "preproc" $PER_GPU }
    "selection"  { Run-Group "selection" $PER_GPU }
    "cl_main"    { Run-Group "cl_main" $PER_GPU }
    "cl_sens"    { Run-Group "cl_sens" $PER_GPU }
    "histopoc"   { if (-not (Test-Path "work_poc\index.csv")) { python $S prepare_folder --root $POC --work work_poc }
                   python $S run --group histopoc --work_folder work_poc --gpus $GPUS --per_gpu $PER_GPU --workers $WORKERS | Tee-Object -FilePath "logs_histopoc.txt" -Append }
    "noise"      { python $S noise --workers $WORKERS | Tee-Object -FilePath "logs_noise.txt" -Append }
    "bach"       { python $S bach --bach_root $BACH | Tee-Object -FilePath "logs_bach.txt" -Append }
    "complexity" { python $S complexity | Tee-Object -FilePath "logs_complexity.txt" -Append }
    "figures"    { python $S figures }
    "analyze"    { python $S analyze }
    default      { Write-Host "usage: .\run_all.ps1 {install|prepare|smoke|components|kd_sens|vqc|backbones|preproc|selection|cl_main|cl_sens|histopoc|noise|bach|complexity|figures|analyze}" }
}
