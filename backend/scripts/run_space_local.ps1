# Run the app the way the free CPU Space does (no GPU, 2 threads, cached answers) on port 7860.
$env:CUDA_VISIBLE_DEVICES = "-1"  # an empty string would unset the variable in PowerShell
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:LLM_BACKEND = "transformers"
$env:GENERATION = "cache_first"
$env:AYURPARAM_CPU_DTYPE = "bfloat16"
$env:LIVE_MAX_NEW_TOKENS = "96"
Set-Location (Join-Path $PSScriptRoot "..")
& .\.venv\Scripts\python.exe -m uvicorn pramana.main:app --host 127.0.0.1 --port 7860
