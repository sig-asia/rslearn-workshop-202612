# Fine-tuning OlmoEarth on the dragon cluster

Handoff notes for fine-tuning OlmoEarth v1.2 (BASE and NANO) with rslearn on tkunlamai's
`labels` dataset on the dragon Slurm cluster. These notes replace the streetview-query-platform
repository as the source of context. State as of 2026-12-01.

## Files in this folder

| Path | Purpose |
|---|---|
| `model.yaml`, `run_finetune.sh` | BASE run: 6× L4 on dragon02. Run name `run_01122026`, predictions go to the dataset layer `output`. |
| `nano/model.yaml`, `nano/run_finetune.sh` | NANO run: 6× T4 on dragon01. Run name `run_nano_01122026`, predictions go to the layer `output_nano`. |
| `split_windows.py` | Tags each window `options.split = train/val` by hashing its name (about 12.5% val). Skips the `predict` group. **Already run.** |
| `config.json` | A local copy of the dataset config. **Out of date**: it has neither the `output` nor the `output_nano` layer. Don't copy it over the real config. |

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

- 13,250 windows. Groups are named `c2s__<id>_<date>`, and there is also a `predict` group.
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

Edit the files in this folder, then copy them over.

From the Mac:
```bash
rsync -av ~/src/sig/rslearn/scratch/ dragon00:olmoearth_finetune/
rsync -av ~/src/sig/rslearn/scratch/nano/ dragon00:olmoearth_finetune_nano/
```

On dragon00, as yourself. The `tar` pipe reads the files as you and writes them as tkunlamai:
```bash
tar -C ~/olmoearth_finetune -c model.yaml run_finetune.sh split_windows.py | sudo -u tkunlamai tar -C /home/tkunlamai/olmoEarth/finetune -x
tar -C ~/olmoearth_finetune_nano -c . | sudo -u tkunlamai tar -C /home/tkunlamai/olmoEarth/finetune-nano -x
```

A running job has already read its `model.yaml`, so copying a new one only affects jobs submitted afterwards.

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

## State as of 2026-12-01

- **Data:** materialize (job 251685) and the train/val split are done. The `output` and `output_nano` layers are in the dataset config.
- **BASE fit:** job 251727 was running on dragon02 with all 6 GPUs, started at about 07:20. Check it with `sacct -j 251727`. It will hit the 24-hour limit at about epoch 80; resubmit the BASE fit command to continue from `last.ckpt`.
- **NANO fit:** the last attempt failed with the attention OOM above. The `autocast_dtype: float16` fix is in `nano/model.yaml` locally, but **hasn't been copied to dragon or tested yet**. Copy it over, check with `grep -n autocast_dtype /home/tkunlamai/olmoEarth/finetune-nano/model.yaml`, then submit the NANO fit command.
  - If it still runs out of memory in attention, add `sdpa_backends: ["efficient"]` under `autocast_dtype`.
  - If the loss becomes `nan`, float16 is overflowing on the T4s. Run NANO on an L4 or GB10 node instead.
- **Predict:** not run yet for either model. The user will run it by hand after fit.
- **Not checked:** whether the 3 materialize logs show mostly `materialized` with few `failed`:
  ```bash
  grep -h -A12 'Materialize Summary' /home/tkunlamai/olmoEarth/materialize-251685_*.log
  ```
