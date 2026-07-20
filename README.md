# ActSWM

**Action-Sensitive World Models for Long-Horizon Planning in Open-World Games**

ActSWM is a lightweight latent world model for action-conditioned prediction and planning in open-world game environments. It builds on a JEPA-style latent prediction backbone and adds rollout-level objectives that keep predicted futures sensitive to the candidate action sequence. The goal is to make planning compare action consequences, rather than only matching likely future states.

<p align="center">
  <img src="assets/actswm_overview.png" width="95%" alt="ActSWM overview">
</p>

## Highlights

- **Action-sensitive latent dynamics.** ActSWM trains latent rollouts to remain distinguishable under different future action sequences.
- **Multi-step rollout training.** The model is trained under autoregressive rollout conditions to reduce long-horizon compounding error.
- **Fixed inverse-dynamics readout.** A randomly initialized, parameter-frozen inverse-dynamics module regularizes latent transitions to preserve action-discriminative information.
- **Planning and action recovery.** The repository includes training, step-drift evaluation, CEM planning, and offline local action-recovery evaluation code.

## Repository Structure

```text
ActsWM/
├── data/                    # Dataset construction and loading
├── envs/                    # Conda environment files
├── eval/                    # Step-drift / rollout evaluation
├── inference/               # CEM planning demo
├── model/                   # JEPA world model, predictor, IDM, utilities
├── paper_package/           # Offline local action-recovery evaluation
├── train/                   # Training entry point and configs
├── assets/                  # Public README assets
├── LICENSE
└── README.md
```

Key files:

- `train/train.py`: training entry point
- `train/config/train.yaml`: default ActSWM training configuration
- `train/config/data/minecraft.yaml`: dataset configuration
- `model/module.py`: predictor, action encoder, inverse-dynamics module, and loss-related modules
- `model/jepa.py`: JEPA world-model wrapper
- `eval/eval.py`: step-drift rollout evaluation
- `inference/inference.py`: CEM planning entry point
- `paper_package/cem_eval.py`: offline local action-recovery evaluation

## Installation

The project uses Python 3.10. We provide separate environments for training and simulation/evaluation.

Create the training environment:

```bash
conda env create -n actswm-train -f envs/training.yml
conda activate actswm-train
```

Create the simulation environment:

```bash
conda env create -n actswm-sim -f envs/simulation.yml
conda activate actswm-sim
```

If you use custom environment names, replace `actswm-train` and `actswm-sim` with your preferred names.

## Data

The default data configuration is stored in:

```text
train/config/data/minecraft.yaml
```

The loader expects an HDF5-style dataset with at least:

- `pixels`: RGB observations
- `action`: environment actions

Set the dataset root and dataset name through Hydra overrides:

```bash
python train/train.py \
  data.dataset.cache_dir=/path/to/dataset_root \
  data.dataset.name=your_dataset_name
```

For new datasets, update `train/config/data/minecraft.yaml` or provide an additional Hydra data config.

## Training

Run ActSWM training from the repository root:

```bash
python train/train.py trainer.devices=1
```

Common overrides:

```bash
python train/train.py trainer.devices=1 trainer.precision=32-true
python train/train.py trainer.devices=1 subdir=my_run
python train/train.py trainer.devices=1 loader.batch_size=16
python train/train.py trainer.devices=1 trainer.max_steps=2000
```

The default training configuration uses:

- ViT-tiny encoder
- 32-frame latent context
- 12-step rollout training
- SIGReg latent regularization
- action-sensitivity hinge loss
- fixed inverse-dynamics readout loss

Training outputs are written to:

```text
./runs/${output_model_name}/${subdir}
```

Typical outputs include:

- `config.yaml`
- `split_meta.json`
- `split_indices.pt`
- `last.ckpt`
- step checkpoints

TensorBoard logs are written to:

```text
./run/tensorboard/${output_model_name}/${subdir}
```

Start TensorBoard with:

```bash
tensorboard --logdir ./run/tensorboard --host 0.0.0.0 --port 6006
```

## Step-Drift Evaluation

Step-drift evaluates whether long-horizon rollouts remain both accurate and action-sensitive. The evaluator compares rollouts conditioned on ground-truth future actions against rollouts conditioned on zero future actions.

```bash
python eval/eval.py \
  --lewm-ckpt /path/to/model.ckpt \
  --data-h5 /path/to/dataset.h5 \
  --output-dir /path/to/eval_output \
  --history-size 32 \
  --horizon 32 \
  --frameskip 4
```

The key outputs are:

- cosine similarity under ground-truth actions
- cosine similarity under zero actions
- action gap between the two rollouts

## CEM Planning

The planning entry point rolls out the world model under candidate action sequences and uses CEM to select actions.

```bash
python inference/inference.py \
  --lewm-ckpt /path/to/model.ckpt \
  --action-stats-h5 /path/to/dataset.h5 \
  --task mine_stone \
  --output-dir /path/to/inference_output
```

Supported task names and runtime requirements depend on the installed Minecraft / MineStudio environment. Make sure the simulation environment is configured before running closed-loop planning.

## Offline Local Action Recovery

The offline evaluator tests whether learned latent transitions support recovering actions from local video windows. It searches over candidate action sequences with CEM and compares recovered actions with ground-truth labels.

```bash
python paper_package/cem_eval.py \
  --ckpt /path/to/model.ckpt \
  --h5 /path/to/video_actions.h5 \
  --output /path/to/results.json \
  --model actswm \
  --device cuda \
  --num-episodes 15 \
  --horizon 16 \
  --history-size 2 \
  --goal-offset 32
```

The script reports:

- CEM latent recovery cost
- random-action baseline cost
- ground-truth action cost
- action gap
- key-level action accuracy

## Configuration Notes

The default ActSWM objective combines:

```text
L = L_pred + lambda_sig L_sig + lambda_hinge L_hinge + lambda_idm L_idm
```

where:

- `L_pred` is the multi-step latent rollout prediction loss.
- `L_sig` is SIGReg latent regularization.
- `L_hinge` separates ground-truth-action and zero-action rollouts.
- `L_idm` is computed with a fixed inverse-dynamics readout and backpropagates through latent states into the world model.

The main loss weights are configured in `train/config/train.yaml`.

## Reproducibility

The repository includes:

- model and optimizer construction
- dataset loading and preprocessing
- default training configuration
- step-drift evaluation
- CEM planning entry point
- offline action-recovery evaluation
- environment specifications

Random seeds and core hyperparameters are specified in the Hydra configs. For exact reproduction, use the released checkpoints, datasets, and command-line overrides associated with each experiment.

## Citation

If you find this repository useful, please cite:

```bibtex
@article{actswm2027,
  title   = {ActSWM: Action-Sensitive World Models for Long-Horizon Planning in Open-World Games},
  author  = {Anonymous Authors},
  journal = {Under Review},
  year    = {2027}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
