# ActsWM

这是一个用于训练、评估和仿真推理 Minecraft Action-sensitive World Model 的开源仓库。

当前仓库包含：

- 训练入口
- 模型代码
- 数据集加载与预处理
- 一份默认训练配置
- drift 评估代码
- 仿真环境推理代码
- 训练环境与仿真/测试环境配置

## 目录结构

- `train/train.py`：训练入口
- `train/config/train.yaml`：默认训练配置
- `train/config/data/minecraft.yaml`：数据集配置
- `data/build.py`：数据集构建、预处理、数据切分、DataLoader
- `data/steve1_dataset.py`：保留的 STEVE-1 数据集实现
- `model/build.py`：模型与优化器构建
- `model/jepa.py`：JEPA world model 封装
- `model/module.py`：predictor、IDM 和相关模块
- `model/utils.py`：训练中用到的 callback、预处理和工具函数
- `eval/eval.py`：drift 评估入口
- `inference/inference.py`：CEM 规划演示入口
- `envs/training.yml`：训练环境
- `envs/simulation.yml`：仿真/测试环境

## 环境准备

本项目使用 Python 3.10。

### 1. 创建训练环境

```bash
conda env create -n actswm-train -f envs/training.yml
conda activate actswm-train
```

### 2. 创建仿真/测试环境

```bash
conda env create -n actswm-sim -f envs/simulation.yml
conda activate actswm-sim
```

如果希望使用别的环境名，可以把命令中的 `actswm-train` 或 `actswm-sim` 替换成自己的名字。

## 如何启动训练

在仓库根目录执行：

```bash
python train/train.py trainer.devices=1
```

训练默认读取的配置文件是：

```text
train/config/train.yaml
```

常用覆盖参数示例：

```bash
python train/train.py trainer.devices=1 trainer.precision=32-true
python train/train.py trainer.devices=1 subdir=my_run_name
python train/train.py trainer.devices=1 loader.batch_size=16
```

### 服务器小数据试跑

在服务器 `/root/autodl-tmp/ActsWM` 中，推荐先用最小的 `training_data3.h5` 做一次短训练，确认 loss、梯度、checkpoint 和 TensorBoard 都正常。

```bash
cd /root/autodl-tmp/ActsWM
conda activate lewm

python train/train.py \
  data.dataset.cache_dir=/root/autodl-tmp \
  data.dataset.name=training_data3 \
  subdir=small_training_data3_fix_v1 \
  trainer.devices=1 \
  trainer.accelerator=gpu \
  trainer.strategy=auto \
  trainer.max_steps=2000 \
  trainer.checkpoint_every_steps=500 \
  num_sanity_val_steps=0 \
  action_eval_every_steps=200 \
  loader.batch_size=8 \
  tensorboard.enabled=true
```

如果只想做 smoke test，`trainer.max_steps=2` 可以完整跑过两个 batch。不要用 `trainer.max_steps=1`，当前 cosine scheduler 在 1 step 情况下会出现除零，这不是模型代码问题。

`early_stopping` 默认不启用；如果手动设置 `early_stopping.enabled=true`，需要同时确认 `early_stopping.monitor` 对应的 metric 会被训练或验证循环实际记录。

### 查看 TensorBoard

训练配置默认把 TensorBoard 写到：

```text
./run/tensorboard/${output_model_name}/${subdir}
```

在服务器上启动：

```bash
cd /root/autodl-tmp/ActsWM
conda activate lewm
tensorboard --logdir ./run/tensorboard --host 0.0.0.0 --port 6006
```

如果需要从本地浏览器查看，可以在本地开 SSH tunnel：

```bash
ssh -p 25136 -L 6006:127.0.0.1:6006 root@connect.westc.seetacloud.com
```

然后打开：

```text
http://127.0.0.1:6006
```

## 训练输出

训练输出默认保存在：

```text
./runs/${output_model_name}/${subdir}
```

典型输出包括：

- `config.yaml`
- `split_meta.json`
- `split_indices.pt`
- `last.ckpt`
- 按 step 保存的 checkpoint

## 数据集说明

默认数据配置位于：

```text
train/config/data/minecraft.yaml
```

如果你的数据路径与当前配置不同，需要修改这里的内容，尤其是：

- `dataset.cache_dir`
- 数据文件命名和对应配置

例如：

```yaml
dataset:
  cache_dir: /path/to/dataset_root
```

## 评估

drift 评估入口：

```bash
python eval/eval.py \
  --lewm-ckpt /path/to/model.ckpt \
  --data-h5 /path/to/dataset.h5 \
  --output-dir /path/to/eval_output \
  --history-size 32 \
  --horizon 32 \
  --frameskip 4
```

## 仿真推理

CEM 规划演示入口：

```bash
python inference/inference.py \
  --lewm-ckpt /path/to/model.ckpt \
  --action-stats-h5 /path/to/dataset.h5 \
  --task mine_stone \
  --output-dir /path/to/inference_output
```

如果你的仿真环境依赖 MineStudio 或 Minecraft 运行时，请先按本地环境要求安装并设置相关环境变量。

## 许可证

本仓库使用 `MIT License`。

仓库根目录已包含：

- `LICENSE`

## 实验结果

### 实验一：长程预测（Step Drift）

我们在 Minecraft 数据集上评估了不同配置下世界模型的 32 步 rollout 累积误差。

![Step Drift Comparison](assets/step_drift_two_panel.png)

- **(a) 预测质量随 Rollout 深度变化**：我们的方法（Ours）在 32 步时仍保持高余弦相似度（>0.92），而基线模型在第 2 步即显著下降。
- **(b) GT vs Zero-Action 预测（第 31 步）**：我们的模型在给定真实动作时预测准确，在给定零动作时预测显著变差（Δ=0.760），证明模型对动作信号敏感。其他模型两者相近，说明它们忽略了动作。


### 实验二：规划实验（Planning）

我们在 3 个 Minecraft 任务上评估了规划成功率（history size=3）：

![Planning Results](assets/planning_results.png)

| 任务 | LeWM (基线) | ActsWM (Ours) | 提升 |
|------|---------------|----------------|------|
| Place Torch | 0.95 | **1.00** | +5.3% |
| Mine Stone | 0.50 | **0.95** | +90% |
| Build Pillar | 0.55 | **0.85** | +54.5% |


## 说明

- 这个仓库只保留一套默认训练配置，不再保留原始项目中的多实验配置。
- 当前训练逻辑仍然沿用原始项目中的 rollout training 与 IDM loss 设计。

## 本次修复的问题

开源拆分版中，模型训练可能退化为对动作不敏感：给定 GT action 和 zero action 时，rollout latent 很接近。主要原因是：

- `loss.idm.stop_grad=true` 的语义没有完全落实。IDM 虽然没有进入 optimizer，但参数仍然 `requires_grad=True`，和“冻结 IDM，用 IDM loss 逼 latent transition 携带动作信息”的设计不一致。现在 deterministic IDM 在 stop-grad 模式下会显式 `requires_grad_(False)`。
- 原来的 IDM loss 主要作用在 encoder 从真实图像得到的 GT latent transition 上；`idm_loss_on_pred` 只是记录日志，没有进入总 loss。这样 predictor 仍然可以学到 action-insensitive rollout。现在 rollout-predicted latent transition 的 IDM loss 会按 `loss.idm.pred_weight` 加入总 loss，默认 `1.0`。
- action-effect 的 zero-action 分支原来把 history action 也置零，比较信号混杂。现在 zero 分支保留相同 observed history，只把 future action 置零，使训练和评估都对应“同一历史下换动作”的 action sensitivity。
- 服务器上的 HDF5 action 是 `uint8`，normalizer 需要先转成 float 再计算均值和方差，否则会在 `mean()` 处崩溃。
- `training-fixes` 分支曾默认启用 EarlyStopping，但监控的 `validate/pred_loss_epoch` 没有被当前训练循环记录，会在 epoch end 抛错。现在 EarlyStopping 默认关闭，只有配置 `early_stopping.enabled=true` 时才启用。

已在服务器 `lewm` conda 环境的 `training-fixes` 分支中用 `training_data3.h5` 做过 smoke test：`trainer.max_steps=2` 能完整跑完两个 batch，forward/backward、梯度和 checkpoint 都正常。
