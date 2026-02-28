# TALL Setup Guide (Windows + PowerShell)

This is the full setup path from `git clone` to `python -u main.py`.

It also documents the exact workaround used here because the original Google Drive links in `README.md` are not currently usable.

## 1. Clone

```powershell
git clone <YOUR_REPO_URL> TALL
cd TALL
```

## 2. Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install tensorflow-intel numpy scikit-learn six
```

## 3. Verify dependencies only (no data yet)

Run:

```powershell
.\.venv\Scripts\python.exe -c "import tensorflow as tf, numpy as np, sklearn; print('ok', tf.__version__, np.__version__, sklearn.__version__)"
```

Expected shape:

```text
ok <tf_version> <numpy_version> <sklearn_version>
```

## 4. Why original data links are blocked

Official IDs from `README.md`:

- `1HF-hNFPvLrHwI5O7YvYKZWTeTxC5Mg1K`
- `1zQp0aYGFCm8PqqHOh4UtXfy2U3pJMBeu`
- `1zC-UrspRf42Qiu5prQw4fQrbgLQfJN-P`

On this machine (checked February 28, 2026), these resolve to a Drive "page not found" response and are not downloadable via `gdown`.

## 5. Data fallback used here

### 5.1 Download raw TACoS archive

```powershell
New-Item -ItemType Directory -Force .\downloads | Out-Null
curl.exe -L "https://huggingface.co/datasets/data-process/TACoS-zip/resolve/main/TACoS.rar?download=true" -o .\downloads\TACoS.rar
```

Notes:

- Size is about 10.87 GiB.
- This is raw TACoS corpus data, not the original precomputed CTRL feature package from Drive.

### 5.2 Download TACoS split files (`TACoS_*_samples.txt` and `TACoS_*_videos.txt`)

```powershell
git clone https://github.com/Naman-Bhalla/ACRN_mirror.git ..\ACRN_mirror
New-Item -ItemType Directory -Force .\exp_data\TACoS | Out-Null
Copy-Item ..\ACRN_mirror\exp_data\TACoS\TACoS_* .\exp_data\TACoS\
```

## 6. Generate runtime artifacts expected by `main.py`

Because official precomputed files are unavailable, run:

```powershell
.\.venv\Scripts\python.exe .\tools\prepare_tacos_runtime_data.py --repo-root .
```

This creates:

- `.\exp_data\TACoS\train_clip-sentvec.pkl`
- `.\exp_data\TACoS\val_clip-sentvec.pkl`
- `.\exp_data\TACoS\test_clip-sentvec.pkl`
- `..\TACOS\Interval64_128_256_512_overlap0.8_c3d_fc6\*.npy`
- `..\TACOS\Interval128_256_overlap0.8_c3d_fc6\*.npy`

Important:

- These are deterministic synthetic runtime features so the code executes end-to-end.
- They are not official paper-quality precomputed C3D/skip-thought data.

## 7. Confirm what paths code uses

Current path settings in code:

- `main.py:177` -> `./exp_data/TACoS/train_clip-sentvec.pkl`
- `main.py:178` -> `./exp_data/TACoS/test_clip-sentvec.pkl`
- `main.py:179` -> `../TACOS/Interval128_256_overlap0.8_c3d_fc6/`
- `main.py:180` -> `../TACOS/Interval64_128_256_512_overlap0.8_c3d_fc6/`
- `main.py:205` and `dataset.py:57` -> `./video_allframes_info.pkl`

Check with:

```powershell
rg -n "train_csv_path|test_csv_path|test_feature_dir|train_feature_dir|video_allframes_info" main.py dataset.py
```

## 8. Validate required files before run

```powershell
$required = @(
  ".\video_allframes_info.pkl",
  ".\exp_data\TACoS\train_clip-sentvec.pkl",
  ".\exp_data\TACoS\test_clip-sentvec.pkl",
  "..\TACOS\Interval64_128_256_512_overlap0.8_c3d_fc6",
  "..\TACOS\Interval128_256_overlap0.8_c3d_fc6"
)
$required | ForEach-Object { "{0} => {1}" -f $_, (Test-Path $_) }
```

All should be `True`.

## 9. Run TALL

```powershell
cd <path-to>\TALL
.\.venv\Scripts\Activate.ps1
python -u main.py
```

Evaluation output file:

- `ctrl_test_results.txt`

Stop with `Ctrl+C`.

## 10. Optional smoke run

Set `max_steps = 10` in `main.py`, then:

```powershell
python -u main.py
```

## 11. Common errors

- `FileNotFoundError` for `train_clip-sentvec.pkl`: run Section 6.
- Missing `..\TACOS\...` directories: run Section 6.
- No immediate stdout: startup can take time while data is loaded.
- Wrong working directory: always run from repo root (`TALL`).
