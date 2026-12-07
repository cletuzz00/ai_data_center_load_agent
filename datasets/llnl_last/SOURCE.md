# LLNL LAST Power-Provisioning Dataset (subset)

Source: https://github.com/LLNL/LAST/tree/main/Power-Provisioning-Dataset

Pulled for **held-out evaluation**. These facilities are **not** in [`datasets/registry.yaml`](../registry.yaml) (soft library peers stay Frontier / M100 / MIT / Google / Summit).

| File | Facility | Resolution | Provisioned MW | Manifest |
|------|----------|------------|----------------|----------|
| `Perlmutter_power_60_sec.csv` | NERSC Perlmutter | 60 s | 6.9 | [`perlmutter/`](perlmutter/) |
| `Cori_power_30_sec.csv` | NERSC Cori | 30 s | 5.7 | [`cori/`](cori/) |
| `Lumi_power_10_min.csv` | CSC LUMI | 10 min | 7.973 | [`lumi/`](lumi/) |
| `Hawk_power_15_min.csv` | HLRS Hawk | 15 min | 3.45 (TDP 4.49) | [`hawk/`](hawk/) |

Upstream `README.md` and `NOTICE.txt` are copied as-is. CSVs are gitignored under `datasets/**/*.csv`.

Metadata (capacity, campaign windows, TDP) comes from the ICS'25 LAST paper Table 1 (`doi:10.1145/3721145.3734532`). `--target-mw` values below are train-split mean total MW from `python -m engine.measured derive-spec`.

`--message` briefs follow the Requirements style (fleet → GPU/node watts → PUE/PSU → scheduling). PUE and some node accessory watts are modeling assumptions where LAST only publishes facility totals. Authoritative copies live in [`notebooks/eval_explorer.py`](../../notebooks/eval_explorer.py) (`LAST_TARGETS`); print with:

```bash
PYTHONPATH=. python -c "from notebooks.eval_explorer import LAST_TARGETS, pipeline_command
for t in LAST_TARGETS:
    print(pipeline_command(t)); print()"
```

## Pipeline commands (held-out hard validation)

Requires Ollama + models from `config/models.yaml`. `--no-measured-library` keeps soft peers from contaminating the held-out test.

```bash
# Perlmutter (~2.583 MW train mean)
PYTHONPATH=. python -m pipeline \
  --run-id eval-perlmutter \
  --message 'Generate a 24-hour electrical load profile for a 6.9 MW NERSC Perlmutter-class HPC AI/training facility. Fleet: 1,792 GPU nodes, 4 GPUs per node (NVIDIA A100). Each GPU draws 100 W idle and 400 W at max. CPU 280 W, memory 150 W, other node power 80 W per node. PSU efficiency 0.94, PUE 1.1, power factor 0.95, cooling fraction of overhead 0.85. Workload type: mixed. Timestep 60 seconds. Random seed 42. Workload type: mixed. Scheduling: about 55% of GPUs run long training/HPC jobs at ~0.85 utilization, mean duration about 4 hours, arriving steadily. About 25% run shorter batch jobs at ~0.7 utilization, mean duration about 45 minutes, poisson arrivals. Idle floor utilization 0.15.' \
  --target-mw 2.583 \
  --measured-dataset datasets/llnl_last/Perlmutter_power_60_sec.csv \
  --measured-manifest datasets/llnl_last/perlmutter/manifest.yaml \
  --no-measured-library

# Cori (~3.388 MW train mean)
PYTHONPATH=. python -m pipeline \
  --run-id eval-cori \
  --message 'Generate a 24-hour electrical load profile for a 5.7 MW NERSC Cori-class HPC facility. Fleet: 9,688 nodes, 1 GPU-equivalent accelerator per node (model each KNL node as one accelerator socket). Each accelerator draws 80 W idle and 215 W at max. CPU 120 W, memory 60 W, other node power 40 W per node. PSU efficiency 0.92, PUE 1.2, power factor 0.95, cooling fraction of overhead 0.85. Workload type: mixed. Timestep 30 seconds. Random seed 42. Workload type: mixed. Scheduling: about 70% of accelerators run long HPC jobs at ~0.8 utilization, mean duration about 3 hours, arriving steadily. About 15% run shorter batch jobs at ~0.6 utilization, mean duration about 30 minutes, poisson arrivals. Idle floor utilization 0.2.' \
  --target-mw 3.388 \
  --measured-dataset datasets/llnl_last/Cori_power_30_sec.csv \
  --measured-manifest datasets/llnl_last/cori/manifest.yaml \
  --no-measured-library

# Lumi (~4.036 MW train mean)
PYTHONPATH=. python -m pipeline \
  --run-id eval-lumi \
  --message 'Generate a 24-hour electrical load profile for a 7.973 MW CSC LUMI-G-class AI/HPC facility. Fleet: 2,560 GPU nodes, 4 GPUs per node (AMD Instinct MI250X). Each GPU draws 150 W idle and 560 W at max. CPU 280 W, memory 200 W, other node power 100 W per node. PSU efficiency 0.94, PUE 1.1, power factor 0.95, cooling fraction of overhead 0.85. Workload type: mixed. Timestep 600 seconds. Random seed 42. Workload type: mixed. Scheduling: about 65% of GPUs run long training jobs at ~0.9 utilization, mean duration about 6 hours, arriving steadily. About 20% run medium HPC jobs at ~0.75 utilization, mean duration about 90 minutes, poisson arrivals. Idle floor utilization 0.12.' \
  --target-mw 4.036 \
  --measured-dataset datasets/llnl_last/Lumi_power_10_min.csv \
  --measured-manifest datasets/llnl_last/lumi/manifest.yaml \
  --no-measured-library

# Hawk (~2.799 MW train mean; provisioned 3.45 MW)
PYTHONPATH=. python -m pipeline \
  --run-id eval-hawk \
  --message 'Generate a 24-hour electrical load profile for a 3.45 MW HLRS Hawk-class HPC facility (nameplate TDP about 4.49 MW; site is hardware-overprovisioned so stay under 3.45 MW provisioned). Fleet: 5,632 nodes, 1 GPU-equivalent accelerator per node for the AI/expansion partition model. Each accelerator draws 100 W idle and 400 W at max. CPU 250 W, memory 100 W, other node power 50 W per node. PSU efficiency 0.93, PUE 1.25, power factor 0.95, cooling fraction of overhead 0.85. Workload type: mixed. Timestep 900 seconds. Random seed 42. Workload type: mixed. Scheduling: about 75% of accelerators run long HPC jobs at ~0.85 utilization, mean duration about 4 hours, arriving steadily. About 10% run shorter jobs at ~0.65 utilization, mean duration about 40 minutes, poisson arrivals. Idle floor utilization 0.18.' \
  --target-mw 2.799 \
  --measured-dataset datasets/llnl_last/Hawk_power_15_min.csv \
  --measured-manifest datasets/llnl_last/hawk/manifest.yaml \
  --no-measured-library
```

## Evaluate runs

```bash
pip install -e ".[viz]"
jupyter notebook notebooks/evaluate_last.ipynb
```

The notebook skips systems with incomplete CSV/meta, shows pending when `runs/eval-*/final/` is missing, and scores completed runs against the chronological holdout.
