# Fine-tuning OlmoEarth on the dragon cluster

Handoff notes for fine-tuning OlmoEarth v1.2 (BASE and NANO) with rslearn on tkunlamai's
`labels` dataset on the dragon Slurm cluster. These notes replace the streetview-query-platform
repository as the source of context. State as of 2026-12-02.

## Files in this folder

| Path | Purpose |
|---|---|
| `model.yaml`, `run_finetune.sh` | BASE run: 6× L4 on dragon02. Run name `run_01122026`, predictions go to the dataset layer `output`. |
| `nano/model.yaml`, `nano/run_finetune.sh` | NANO run: 6× T4 on dragon01. Run name `run_nano_01122026`, predictions go to the layer `output_nano`. |
| `split_windows.py` | Tags each window `options.split = train/val` by hashing its name (about 12.5% val). Skips a `predict` group if there is one. **Already run.** |
| `config.json` | A local copy of the dataset config. **Out of date**: it has neither the `output` nor the `output_nano` layer. Don't copy it over the real config. |
| `confusion_matrix_printer.py` | Lightning callback for `rslearn model test`: prints the confusion matrix and per-class scores to the log and saves `confusion_matrix.json` in the run folder. See [Test with a confusion matrix](#test-with-a-confusion-matrix). |
| `local/` | Running the fine-tuned checkpoints on the Mac. See [Predicting on the Mac](#predicting-on-the-mac). |
| `weights/nano/`, `weights/base/` | Checkpoints copied from dragon (git-ignored). `weights/base/run_01122026/best.ckpt` is an incomplete copy (815 MB of 1.28 GB); use `weights/base/best.ckpt`. |

`run_finetune.sh` sets `DATASET_PATH`, `MANAGEMENT_DIR` (default `$HOME/olmoearth_finetune/project_data`),
`PROJECT_NAME`, `RUN_NAME`, `WANDB_MODE=offline`, and requires `NUM_CLASSES`. It then runs
`rslearn model <fit|predict> --config <its own folder>/model.yaml`.

## The cluster

| Node | Hardware | Arch | Allocatable CPUs | Notes |
|---|---|---|---|---|
| dragon00 | entry node | x86_64 | — | The only node with the Slurm commands (`sbatch`, `srun`, `squeue`, `sinfo`). Submit everything from here. |
| dragon01 | 6× T4 (16 GB, compute capability 7.5) | x86_64 | 38 of 40 (`CoreSpecCount=2`) | No bf16. About 755 GB RAM. |
| dragon02 | 6× L4 (24 GB, about 22 GB usable, compute capability 8.9) | x86_64 | 46 of 48 (`CoreSpecCount=2`) | bf16 supported. About 1 TB RAM. Was in the reservation `tk_olmo`. |
| dragon03 | CPU only, 168 cores | x86_64 | | For `prepare`, `materialize` and other CPU work. |
| dragon04–06 | 1× GB10 each | **aarch64** | | tkunlamai's virtual environment (x86_64 wheels) **can't run here**. |

- The home folders (`/home/...`) are shared across all nodes.
- Accounts come from Active Directory. Files are owned by `tkunlamai:domain users`, and every account is in `domain users`.

## Where things are on dragon

| What | Path |
|---|---|
| Python virtual environment (rslearn, torch, lightning) | `/home/tkunlamai/olmoEarth/.venv` |
| Dataset root | `/home/tkunlamai/olmoEarth/data/datasets/labels` |
| BASE job folder (config, script, `logs/`, `wandb/`) | `/home/tkunlamai/olmoEarth/finetune` |
| NANO job folder | `/home/tkunlamai/olmoEarth/finetune-nano` |
| BASE checkpoints (`last.ckpt`, `best.ckpt`) | `/home/tkunlamai/olmoearth_finetune/project_data/olmoearth_labels/run_01122026/` |
| NANO checkpoints | `/home/tkunlamai/olmoearth_finetune/project_data/olmoearth_labels/run_nano_01122026/` |
| Materialize logs | `/home/tkunlamai/olmoEarth/materialize-251685_{0,1,2}.log` |
| Dataset config backups | `.../labels/config.json.bak-20261201` (before `output`), `.../labels/config.json.bak-nano` (before `output_nano`) |
| Staging copies of this folder, in the user's own home | `~/olmoearth_finetune/` (BASE), `~/olmoearth_finetune_nano/` (NANO) |

### The dataset

- 13,250 windows, in groups named `c2s__<id>_<date>`, `sen1floods11__<country>_<id>`, `worldfloods__<event>` and `gfip__cambodia_20241001`. Every window is tagged train or val. **There is no `predict` group**, so the dataset has no windows set aside for prediction.
- Layers:
  - `sentinel1`: vv/vh, float32, from Planetary Computer
  - `sentinel2_l2a`: 12 bands, uint16
  - `sentinel2_scl`
  - `label`: uint8, 255 = no data
  - `output` and `output_nano`: added for predictions; they have no data source
- **`NUM_CLASSES=2`** (labels 0 and 1).
- Usable examples: 11,760 train and 1,167 val. Windows without `sentinel2_l2a` are skipped (274 train, 49 val). `sentinel1` is optional.

## Rules that every command depends on

1. **Run everything as tkunlamai.** The user can't write to the dataset and has sudo. Open tkunlamai's shell first and then type the commands; don't put them after `sudo -u tkunlamai -i <command>`. With `-i`, sudo passes `$` to tkunlamai's login shell without escaping it, so `$VARS` in a `--wrap` string get expanded at submission time and come out empty.
   ```bash
   sudo -u tkunlamai -i
   ```
   Don't change permissions with `chmod`, ACLs or groups. The `acl` package isn't installed, and making the dataset group-writable would open it to every account in `domain users`.
2. **Submit from dragon00 only.** Compute nodes have no Slurm client commands, so a job can't call `srun`. Multi-GPU training therefore uses **one Slurm task**, and Lightning starts one process per GPU itself. For this, the job sets `export SLURM_JOB_NAME=bash`, which makes Lightning treat the job as interactive instead of expecting `srun` to have started the processes. `srun --jobid=<id> --overlap <cmd>` does work from dragon00, for example to run `nvidia-smi` inside a job.
3. **Use `--wrap 'bash /path/run_finetune.sh'`**, never `sbatch run_finetune.sh`. Slurm runs a submitted script from its spool folder, so the script's `SCRIPT_DIR` would point there and it wouldn't find `model.yaml`.
4. **Each `--wrap` starts with:**
   - `ulimit -n $(ulimit -Hn)`. Without it, the DataLoader fails with `RuntimeError: received 0 items of ancdata` because it runs out of file descriptors.
   - `export PATH=/home/tkunlamai/olmoEarth/.venv/bin:$PATH`. The script calls plain `rslearn`.
   - `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The BASE run's memory is very tight.
5. **Always give `--mem`.** Without it, Slurm reserves the whole node's memory. Also keep the total CPUs within the allocatable count in the table above. Asking for 48 on dragon02 gave `BadConstraints`.
6. **The `--wrap` string goes in single quotes**, so that `$(...)` and `$PATH` are expanded inside the job, not when submitting.
7. **Fit resumes on its own.** With `management_dir` set, `fit` continues from `last.ckpt` (`load_checkpoint_mode=auto`), and `predict` loads `best.ckpt`. After a time limit, resubmit the same command with the same `RUN_NAME`.

## Updating config files on dragon

Edit the files in this folder, then copy them over. The Mac's SSH alias for dragon00 is `sig-dragon00` (see `~/.ssh/config`); it needs the VPN.

From the Mac:
```bash
rsync -av ~/src/sig/rslearn/scratch/ sig-dragon00:olmoearth_finetune/
rsync -av ~/src/sig/rslearn/scratch/nano/ sig-dragon00:olmoearth_finetune_nano/
```

On dragon00, as yourself. The `tar` pipe reads the files as you and writes them as tkunlamai:
```bash
tar -C ~/olmoearth_finetune -c model.yaml run_finetune.sh split_windows.py | sudo -u tkunlamai tar -C /home/tkunlamai/olmoEarth/finetune -x
tar -C ~/olmoearth_finetune_nano -c . | sudo -u tkunlamai tar -C /home/tkunlamai/olmoEarth/finetune-nano -x
```

A running job has already read its `model.yaml`, so copying a new one only affects jobs submitted afterwards. While a job is running, copy only the files you changed. Bash reads a running script as it goes, so overwriting `run_finetune.sh` under a running job can break it.

## Commands, in tkunlamai's shell on dragon00

### BASE fit: 6× L4 on dragon02

```bash
cd ~/olmoEarth/finetune

NUM_CLASSES=2 sbatch \
    --job-name=olmoearth-fit \
    --reservation=tk_olmo \
    --nodelist=dragon02 \
    --nodes=1 \
    --ntasks=1 \
    --gres=gpu:6 \
    --cpus-per-task=42 \
    --mem=192G \
    --time=1-00:00:00 \
    --output=logs/%x-%j.log \
    --wrap 'ulimit -n $(ulimit -Hn); export SLURM_JOB_NAME=bash; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export PATH=/home/tkunlamai/olmoEarth/.venv/bin:$PATH; exec bash /home/tkunlamai/olmoEarth/finetune/run_finetune.sh'
```

- Drop `--reservation=tk_olmo` if `scontrol show reservation tk_olmo` says it no longer exists, or if `sinfo` shows dragon02 without `RESERVED`. A reservation that has been removed gives `Requested reservation is invalid`.
- Config: batch 4 per GPU, so 24 per step, about 490 steps per epoch. It ran at about 0.51 it/s, which is about 17–18 minutes per epoch, so 100 epochs is about 29 hours. A 24-hour job reaches roughly epoch 80; resubmit it to continue.

### NANO fit: 6× T4 on dragon01

```bash
cd ~/olmoEarth/finetune-nano

NUM_CLASSES=2 sbatch \
    --job-name=olmoearth-nano-fit \
    --nodelist=dragon01 \
    --nodes=1 \
    --ntasks=1 \
    --gres=gpu:6 \
    --cpus-per-task=36 \
    --mem=128G \
    --time=1-00:00:00 \
    --output=logs/%x-%j.log \
    --wrap 'ulimit -n $(ulimit -Hn); export SLURM_JOB_NAME=bash; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export PATH=/home/tkunlamai/olmoEarth/.venv/bin:$PATH; exec bash /home/tkunlamai/olmoEarth/finetune-nano/run_finetune.sh'
```

- dragon01 wasn't in a reservation, so there's no `--reservation` here.
- Config: batch 8 per GPU, so 48 per step. `num_workers: 5`, because 6 processes × (5 + 1) = 36 of the 38 allocatable cores.

### Predict: one GPU, after fit has finished

Predictions are written into the dataset windows of the `predict` group: BASE to the layer `output`, NANO to `output_nano`.

**The dataset has no `predict` group yet**, so these commands currently finish with `got 0 examples in split predict` and write nothing (NANO job 251933 did this). Either create `predict` windows for the areas to map first, or predict on the val windows as in [Predict on the val windows](#predict-on-the-val-windows).

BASE:
```bash
cd ~/olmoEarth/finetune

NUM_CLASSES=2 sbatch \
    --job-name=olmoearth-predict \
    --reservation=tk_olmo \
    --nodelist=dragon02 \
    --ntasks=1 \
    --gres=gpu:1 \
    --cpus-per-task=7 \
    --mem=64G \
    --time=04:00:00 \
    --output=logs/%x-%j.log \
    --wrap 'ulimit -n $(ulimit -Hn); export SLURM_JOB_NAME=bash; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export PATH=/home/tkunlamai/olmoEarth/.venv/bin:$PATH; exec bash /home/tkunlamai/olmoEarth/finetune/run_finetune.sh predict'
```

NANO:
```bash
cd ~/olmoEarth/finetune-nano

NUM_CLASSES=2 sbatch \
    --job-name=olmoearth-nano-predict \
    --nodelist=dragon01 \
    --ntasks=1 \
    --gres=gpu:1 \
    --cpus-per-task=6 \
    --mem=64G \
    --time=04:00:00 \
    --output=logs/%x-%j.log \
    --wrap 'ulimit -n $(ulimit -Hn); export SLURM_JOB_NAME=bash; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export PATH=/home/tkunlamai/olmoEarth/.venv/bin:$PATH; exec bash /home/tkunlamai/olmoEarth/finetune-nano/run_finetune.sh predict'
```

### Test with a confusion matrix

`rslearn model test` scores `best.ckpt` on the val split. rslearn only sends its confusion matrix to W&B, and W&B logging is off during `test`, so `confusion_matrix_printer.py` prints it to the log instead. `run_finetune.sh` doesn't pass extra arguments through, so the `--wrap` sets the variables itself and calls `rslearn` directly. Use 1 GPU: with several, Lightning repeats a few samples to even out the GPUs, which skews the counts.

Copy only the callback (not `run_finetune.sh`) while other jobs are running. From the Mac, then on dragon00 as yourself:
```bash
rsync -av ~/src/sig/rslearn/scratch/confusion_matrix_printer.py sig-dragon00:olmoearth_finetune_nano/
tar -C ~/olmoearth_finetune_nano -c confusion_matrix_printer.py | sudo -u tkunlamai tar -C /home/tkunlamai/olmoEarth/finetune-nano -x
```

NANO (job 251937 ran this):
```bash
cd ~/olmoEarth/finetune-nano

sbatch \
    --job-name=olmoearth-nano-test \
    --nodelist=dragon01 \
    --ntasks=1 \
    --gres=gpu:1 \
    --cpus-per-task=6 \
    --mem=64G \
    --time=02:00:00 \
    --output=logs/%x-%j.log \
    --wrap 'ulimit -n $(ulimit -Hn); export SLURM_JOB_NAME=bash; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export PATH=/home/tkunlamai/olmoEarth/.venv/bin:$PATH; export PYTHONPATH=/home/tkunlamai/olmoEarth/finetune-nano; export DATASET_PATH=/home/tkunlamai/olmoEarth/data/datasets/labels MANAGEMENT_DIR=$HOME/olmoearth_finetune/project_data PROJECT_NAME=olmoearth_labels RUN_NAME=run_nano_01122026 NUM_CLASSES=2 WANDB_MODE=offline; exec rslearn model test --config /home/tkunlamai/olmoEarth/finetune-nano/model.yaml --data.init_args.task.init_args.enable_confusion_matrix=true --trainer.callbacks+=confusion_matrix_printer.ConfusionMatrixPrinter'

grep -A10 'Confusion matrix' logs/olmoearth-nano-test-<jobid>.log
```

For BASE, copy the callback to `finetune/` and use `RUN_NAME=run_01122026`, the BASE `model.yaml`, `--nodelist=dragon02` and `--cpus-per-task=7`.

Lightning's `test_accuracy` is the average of the classes' recall, not the share of correct pixels; the callback prints both.

### Predict on the val windows

Writes predictions into the 1,167 val windows (which the model never trained on), so they can be compared with `label` in QGIS. It uses a copy of `model.yaml` with the `predict` group replaced by the val tag. NANO (job 251938 ran this):
```bash
cd ~/olmoEarth/finetune-nano

sed 's/^      groups: \["predict"\]$/      tags:\n        split: "val"/' model.yaml > model_predict_val.yaml
grep -n -A6 'predict_config' model_predict_val.yaml

sbatch \
    --job-name=olmoearth-nano-predict-val \
    --nodelist=dragon01 \
    --ntasks=1 \
    --gres=gpu:1 \
    --cpus-per-task=6 \
    --mem=64G \
    --time=04:00:00 \
    --output=logs/%x-%j.log \
    --wrap 'ulimit -n $(ulimit -Hn); export SLURM_JOB_NAME=bash; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export PATH=/home/tkunlamai/olmoEarth/.venv/bin:$PATH; export DATASET_PATH=/home/tkunlamai/olmoEarth/data/datasets/labels MANAGEMENT_DIR=$HOME/olmoearth_finetune/project_data PROJECT_NAME=olmoearth_labels RUN_NAME=run_nano_01122026 NUM_CLASSES=2 WANDB_MODE=offline; exec rslearn model predict --config /home/tkunlamai/olmoEarth/finetune-nano/model_predict_val.yaml'
```

To copy one group's val windows to the Mac for QGIS:
```bash
G=worldfloods__EMSR279_11TORTOSA_DEL_v1
W=/home/tkunlamai/olmoEarth/data/datasets/labels/windows
mkdir -p ~/olmoearth_qgis/$G
ssh sig-dragon00 "cd $W/$G && ls -d */layers/output_nano | cut -d/ -f1" > ~/olmoearth_qgis/$G/windows.txt
rsync -avr --prune-empty-dirs --files-from=$HOME/olmoearth_qgis/$G/windows.txt \
    --include='*/' --include='layers/output_nano/**' --include='layers/label/**' --include='layers/sentinel2_l2a/**' --exclude='*' \
    sig-dragon00:$W/$G/ ~/olmoearth_qgis/$G/
```

### Monitoring

```bash
squeue -u tkunlamai
sacct -j <jobid>
tail -c 5000 logs/<job-name>-<jobid>.log | tr '\r' '\n' | grep 'Epoch' | tail -n 1
srun --jobid=<jobid> --overlap nvidia-smi
ls -l --time-style=+%H:%M /home/tkunlamai/olmoearth_finetune/project_data/olmoearth_labels/<run name>/
~/olmoEarth/.venv/bin/python -c "import torch; checkpoint = torch.load('<checkpoint folder>/last.ckpt', map_location='cpu', weights_only=False); print('epoch', checkpoint['epoch'], 'step', checkpoint['global_step'])"
scancel <jobid>
```

What each line does, in order:
1. List queued and running jobs.
2. Show a job's final state.
3. Print the latest progress bar line. TQDM redraws one line with `\r`, so `tail -n` shows nothing useful.
4. Show GPU usage inside a job; all 6 GPUs should be close to 100%.
5. Show when checkpoints were written; `last.ckpt` is rewritten after every epoch.
6. Print the epoch and step of the last saved checkpoint.
7. Cancel a job.

Harmless warnings you'll see: `sync_dist=True` recommendations for `val_*` (torchmetrics' `MetricCollection.compute()` already combines results across GPUs), `AccumulateGrad node's stream does not match`, and W&B `resume will be ignored` (offline mode).

## Data preparation, already done

For reference only; these only need running again if the windows change.

```bash
srun --nodelist=dragon03 --cpus-per-task=2 --mem=4G --time=02:00:00 \
    /home/tkunlamai/olmoEarth/.venv/bin/rslearn dataset prepare \
    --root /home/tkunlamai/olmoEarth/data/datasets/labels --workers 2 \
    --retry-max-attempts 5 --retry-backoff-seconds 10
```

`materialize` was run as a 3-task array that splits the window groups between the tasks. Each group goes to exactly one task, so no two tasks write to the same window:
```bash
sbatch \
    --job-name=rslearn-materialize \
    --array=0-2 \
    --exclude=dragon04,dragon05,dragon06 \
    --cpus-per-task=16 \
    --mem=32G \
    --time=12:00:00 \
    --output=/home/tkunlamai/olmoEarth/materialize-%A_%a.log \
    --wrap 'D=/home/tkunlamai/olmoEarth/data/datasets/labels; exec /home/tkunlamai/olmoEarth/.venv/bin/rslearn dataset materialize --root "$D" --group $(ls "$D/windows" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))~3p") --workers "$SLURM_CPUS_PER_TASK" --retry-max-attempts 8 --retry-backoff-seconds 30'
```

The train/val split:
```bash
srun --nodelist=dragon03 --cpus-per-task=8 --mem=16G --time=01:00:00 \
    ~/olmoEarth/.venv/bin/python split_windows.py ~/olmoEarth/data/datasets/labels
```

## Predicting on the Mac

The fine-tuned checkpoints run on an M3 MacBook (16 GB) through MPS, for predicting only. Everything is in `local/`, and the commands run from that folder.

### Setup

- Python: the pyenv Python 3.12 (`.python-version`), with rslearn, torch and lightning installed. OlmoEarth also needs `pip install 'olmoearth-pretrain-minimal>=0.1.3'` (rslearn's `extra` dependency); it is installed.
- `local/dataset/config.json`: a small dataset with `sentinel1`, `sentinel2_l2a`, `output_nano` (NANO) and `output` (BASE). Unlike dragon's config, `sentinel1` has no `time_offset`/`duration`, so any Sentinel-1 scene inside a window's time range is used.
- `local/model.yaml` (NANO) and `local/model_base.yaml` (BASE): copies of the dragon configs for predicting only. Compared with dragon they use `accelerator: auto` (MPS), `devices: 1`, `strategy: auto` (rslearn defaults to DDP, which Lightning refuses on MPS), `precision: 32` and `autocast_dtype: null`. They load the checkpoint with `--ckpt_path` instead of `management_dir`, and predict on the window group named by the `PREDICT_GROUP` environment variable. **Always set `PREDICT_GROUP`**: if it's empty, predict finds 0 windows.
- `local/make_qgis_project.py` with its wrapper `make_qgis_project.sh`: runs with QGIS.app's own Python, GDAL and PyQGIS. For one window group it builds mosaics (VRT) of Sentinel-2, Sentinel-1, NANO and BASE, a NANO vs BASE comparison GeoTIFF, a preview PNG and a styled QGIS project (`<prefix>_flood.qgz`, relative paths).
- Outputs (`dataset/windows/`, `*.vrt`, `*.tif`, `*.qml`, `*.qgz`, logs, previews) are git-ignored.

### Commands

Check imagery before choosing the dates (metadata only, nothing downloaded):
```bash
curl -s -X POST https://planetarycomputer.microsoft.com/api/stac/v1/search -H 'Content-Type: application/json' \
    -d '{"collections":["sentinel-2-l2a"],"bbox":[98.94,18.73,99.05,18.84],"datetime":"2024-09-20T00:00:00Z/2024-10-25T00:00:00Z","limit":100,"fields":{"include":["id","properties.datetime","properties.eo:cloud_cover"],"exclude":["assets","links","geometry","bbox"]}}'
```
Use `"sentinel-1-rtc"` for the radar passes. `sentinel2_l2a` takes the least cloudy scene in the window (`sort_by: eo:cloud_cover`), and the cloud cover is per whole tile, not per area.

Create the windows (256 × 256 px tiles at 10 m in UTM), download, predict with both models, then build the QGIS project:
```bash
cd ~/src/sig/rslearn/scratch/local

rslearn dataset add_windows --root dataset --group chiang_mai_10d --name chiang_mai \
    --box 98.94,18.73,99.05,18.84 --src_crs EPSG:4326 --utm --resolution 10 --grid_size 256 \
    --start 2024-09-30T00:00:00+00:00 --end 2024-10-10T00:00:00+00:00
rslearn dataset prepare --root dataset --group chiang_mai_10d --workers 4
rslearn dataset materialize --root dataset --group chiang_mai_10d --workers 4 --retry-max-attempts 5 --retry-backoff-seconds 10

export DATASET_PATH=dataset PREDICT_GROUP=chiang_mai_10d PYTORCH_ENABLE_MPS_FALLBACK=1
rslearn model predict --config model.yaml --ckpt_path ../weights/nano/best.ckpt
rslearn model predict --config model_base.yaml --ckpt_path ../weights/base/best.ckpt

./make_qgis_project.sh chiang_mai_10d chiang_mai_10d '2024-10-05 (S1 2024-10-09)'
open -a QGIS chiang_mai_10d_flood.qgz
```

- `materialize` can be stopped and run again; it only downloads what's missing. `predict` rewrites every window in the group, so after an interrupted run, run it again in full.
- Speed on the M3, 36 windows: NANO about 50 s, BASE about 3 minutes. Downloading Sentinel-1 and Sentinel-2 takes 6–20 minutes depending on Planetary Computer.

### Window groups and results

| Group | Area | Window | Sentinel-2 | Sentinel-1 | Windows | Water NANO / BASE / both (km²) | QGIS project |
|---|---|---|---|---|---|---|---|
| `predict` | Mueang Chiang Mai (`98.94,18.73,99.05,18.84`) | 2024-10-04 to 10-08 | 2024-10-05 (44% / 69% cloud on tiles 47QNA / 47QMA) | none | 36 | 5.8 / 4.9 / 3.7 | `chiang_mai_flood.qgz` |
| `chiang_mai_10d` | Mueang Chiang Mai, same box | 2024-09-30 to 10-10 | 2024-10-05 | 2024-10-09 23:16 | 36 | 4.4 / 4.7 / 3.3 | `chiang_mai_10d_flood.qgz` |
| `bangkok_10d` | Don Mueang and Lat Phrao (`100.55,13.78,100.64,13.98`) | 2026-09-20 to 09-30 | 2026-09-29 (84% cloud) | 2026-09-27 11:28 (Sentinel-1D) | 45 | pending | pending |

- The Chiang Mai flood peaked around 4–7 October 2024. The Bangkok flood was around 25–30 September 2026: Khlong Lat Phrao and Khlong Prem Prachakon overflowed, flooding Lat Phrao Road and Vibhavadi Rangsit Road at Don Mueang and Lak Si.
- The 10-day windows end before the next radar pass after the peak (Chiang Mai 2024-10-10 03:46 Sentinel-2; Bangkok 2026-10-01 23:08 Sentinel-1), so each window has one radar pass and the two Sentinel-2 tiles come from the same day.
- The `predict` group (Chiang Mai, 4 days) was made first, by hand; its files are named `chiang_mai_sentinel2.vrt`, `chiang_mai_prediction.vrt` (NANO), `chiang_mai_prediction_base.vrt` and `chiang_mai_comparison.tif`.
- BASE predictions use `weights/base/best.ckpt`, from epoch 75 (counting from 0) of the 100-epoch run.

What the Chiang Mai maps show: both models find the Ping River, ponds and reservoirs, and standing water in the southeast. Both miss most of the brown, muddy flood water in the city streets, which looks like wet soil to the optical bands, so the totals are well below the real flooded area. Adding the 2024-10-09 radar pass made the river continuous under the clouds, but it's from four days after the peak, when the water had gone down.

To make another area: run the commands above with a new `--group`, `--name`, `--box` and dates, then set `PREDICT_GROUP` to that group.

## Problems already solved

Don't undo these fixes.

| Symptom | Cause | Fix, already in the files |
|---|---|---|
| `PermissionError` writing `items.json` | The dataset belongs to tkunlamai | Run as tkunlamai |
| `KeyError: Output layer 'output' not found` during **fit** | `RslearnWriter` checks the dataset config for its layer during setup, even when fitting | Added `output` and `output_nano` to the dataset `config.json` on dragon |
| `received 0 items of ancdata` | The open-files limit is too low under Slurm | `ulimit -n $(ulimit -Hn)` in `--wrap` |
| CUDA out of memory on the L4 at batch 16 | Activations from BASE with `patch_size: 4` | `batch_size: 4` |
| Log shows no progress | Lightning's default Rich bar writes nothing to a file until the run ends | `TQDMProgressBar(refresh_rate: 50)` callback |
| `ReqNodeNotAvail`, dragon01/02 `drained` | Root reserved them; the reservation is `tk_olmo` | `--reservation=tk_olmo` for dragon02 while it's active |
| `BadConstraints` | Asked for 48 CPUs (46 allocatable) and 722 GB of memory | 42 CPUs, `--mem=192G` |
| `exec: srun: not found` | No Slurm commands on compute nodes | One task, Lightning starts the processes, `SLURM_JOB_NAME=bash` |
| DDP: `parameters that were not used in producing the loss` | OlmoEarth's embeddings for modalities not fed in, and Sentinel-1 when a batch has none | `strategy: ddp_find_unused_parameters_true` |
| NANO on T4: OOM with `Tried to allocate 16.00 GiB` in `scaled_dot_product_attention` | rslearn's OlmoEarth defaults to `autocast_dtype: bfloat16`; T4s have no memory-efficient attention for bf16, so it built the full attention matrix | `autocast_dtype: float16` in `nano/model.yaml`, plus `precision: 16-mixed` |
| Predict finishes with `got 0 examples in split predict` | The dataset has no `predict` group | Create `predict` windows, or predict on the val windows |
| No confusion matrix after `rslearn model test` | rslearn only logs it to W&B, which is off during `test` | `confusion_matrix_printer.py` callback |

## State as of 2026-12-02

- **Data:** materialize (job 251685) and the train/val split are done. The `output` and `output_nano` layers are in the dataset config.
- **NANO: done.**
  - Fit job 251732 reached `max_epochs=100` at 18:03 on 2026-12-01 (final `val_loss` 0.0527). The float16 fix worked on the T4s.
  - Test job 251937 on the val split with `best.ckpt`: pixel accuracy 0.980, mean IoU 0.942. Class 0: precision and recall 0.987, IoU 0.975. Class 1: precision and recall 0.953, IoU 0.910. Confusion matrix in valid pixels (rows true, columns predicted): `[[32,395,228, 419,703], [421,018, 8,527,127]]`.
  - Predict job 251933 wrote nothing (no `predict` group). Predict-on-val job 251938 wrote `output_nano` into all 1,167 val windows.
- **BASE fit:** job 251727 started at about 07:20 on 2026-12-01 with a 24-hour limit. `best.ckpt` and `last.ckpt` were both written at 04:11 on 2026-12-02, at epoch 75 (counting from 0). The job's final state hasn't been checked. Run `sacct -j 251727`; if it timed out, resubmit the BASE fit command to finish the last epochs from `last.ckpt`, then run the BASE test and predict-on-val jobs.
- **On the Mac:** both models ran on Mueang Chiang Mai (4-day and 10-day windows). Bangkok (`bangkok_10d`): windows created and prepared, imagery download in progress, prediction pending. See [Predicting on the Mac](#predicting-on-the-mac).
- **Not checked:** whether the 3 materialize logs show mostly `materialized` with few `failed`:
  ```bash
  grep -h -A12 'Materialize Summary' /home/tkunlamai/olmoEarth/materialize-251685_*.log
  ```
