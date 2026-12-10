# 从 Qwen 基座训练 2048 单步策略

在仓库根目录执行以下命令。先按仓库 README 安装依赖并将 Release 资产解压到对应路径。全流程在一张支持 BF16 的 NVIDIA GPU 上训练。CUDA PyTorch 提供 TD 自对弈使用的 NVRTC。发布权重的训练设备为 RTX 5070。

```sh
python scripts/train_release.py --out runs/full
```

入口从 `.runtime/qwen_base` 中的 Qwen2.5-0.5B-Instruct 预训练参数开始，使用 Release 中的固定训练数据，重新训练全部 2048 参数。也可用 `--base PATH` 指向本地完整基座。项目使用的上游 revision 为 `7ae557604adf67be50417f59c2c2f167def9a775`。下载基座时需保留权重、配置和 tokenizer 文件。[上游固定版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

最终版本采用 `experiments/paired_20261210/` 的 SFT、DAgger 和 GRPO 谱系，三套适配器均有归档。仓库另保留早期 Kaggle 文本策略 `results/models/llm_rl_qwen05b` 的成品权重与成绩。该次独立试验的元数据引用了未留存的中间适配器 `llm_dagger_5k`，因此早期策略可加载复评，其原始优化轨迹无法从现存文件精确重建。[早期训练元数据](../results/models/llm_rl_qwen05b/train_meta.json)

## 训练流程与数据

1. **SFT 与 DAgger。** 从 `data/teacher_d1aug_r0.npz` 抽取 5,000 个棋盘，使用深度 1 expectimax 重新标注，做两轮 LoRA SFT。新适配器在种子 30000–30009 上走棋。教师为它访问的局面提供动作，将这些样本与 SFT 数据合并，再从同一适配器训练一轮。
2. **GRPO。** 从刚刚生成的 DAgger 适配器出发，从本轮学生访问过的棋盘中采样至多 400 个，每个提示生成四个回答，训练 200 个优化步。每步动作的奖励来自 2048 模拟器。保留的适配器在 `dagger/` 和 `rl/` 中，可用同一组棋盘种子单独比较这一步的影响。
3. **棋盘策略蒸馏。** `src.row_features` 用模拟器生成行移动样本并拟合合并转移。随后把本轮 GRPO 的 LoRA 增量合并到 Qwen 第一个 decoder block，使用 `experiments/distill_inputs/simple/{train,dev}.npz` 的单步教师分布训练棋盘策略。训练集有 100,000 个棋盘，验证集有 17,081 个。每轮按棋盘最大块分层抽样，训练 12 轮。每两轮在 61000–61031 上对局，按平均分保留最佳权重。导出的 `distill/policy.pt` 是后续比较的起点。
4. **行价值与 TD 自对弈。** 从本轮蒸馏模型学习全部 65,536 种行状态的代理价值，更新 384 步，得到 `rows/rows.npy`。第一阶段用这张表和四组对称 n-tuple 训练 65,536 局，起始种子 262000。第二阶段从第一阶段最佳权重继续训练 262,144 局，起始种子 330000。开发集为 76000–76063。优先比较达到 2048 的比例，相同时比较平均分。发布版选中的两阶段检查点分别位于第 65,536 局和第 131,072 局。CUDA 并行累加受线程调度影响，重训时选中的检查点与成绩可能变化。
5. **最终单步 Qwen。** 回到第 3 步的棋盘策略，把第 4 步最佳 TD 权重生成的四组 n-tuple 值、行价值、合并分与首次达到 2048 的奖励作为候选动作特征。每份归档数据采样 48,000 个棋盘，用本轮 TD 重新计算训练目标，执行 192 步 AdamW 后校准读出层。最终部署模型为 `qwen/policy.pt`。游戏每步只需棋盘与合法动作掩码。

最后一阶段固定使用两种来源的历史棋盘。`experiments/reach80/td_demo/train.npz` 包含深度 3 搜索教师在种子 120000–120191 上采集的 191,706 个局面。`experiments/reach80/direct_dagger_labels/train.npz` 包含旧学生在 72660–72819 上访问的 102,157 个局面。两份 `collection.json` 记录了当时的采集策略、种子和行表哈希。训练程序仅读取这两份 NPZ 的 `levels` 与 `masks`。使用发布的数据即可独立训练，采集器见 `src/reach_direct_collect.py`。

若要重建这些数据，以下命令在新目录中重标注蒸馏数据，并用 Release 中的采集策略重新生成两组棋盘。搜索采集器在 Windows 使用 .NET Framework C# 编译器，在 Linux 使用 Mono 与 `mcs`。这两次采集在首次达到 2048、游戏结束或 2,000 步时停止。

```sh
python -m src.distill_teacher --simple-from-dir experiments/distill_inputs --out runs/relabel_simple
python -m src.reach_direct_collect --rows experiments/reach80/value_onpolicy/rows.npy --start 120000 --games 192 --depth 3 --threads 6 --out runs/recollect_td_demo
python -m src.reach_direct_collect --rows experiments/reach80/value/rows.npy --student experiments/reach80/direct_warmup/policy.pt --start 72660 --games 160 --depth 3 --threads 4 --out runs/recollect_dagger
```

## 短程验证与分段训练

```sh
python scripts/train_release.py --out runs/smoke --smoke
```

`--smoke` 保留每个阶段的真实数据加载、优化器更新、GPU 自对弈和 TorchScript 导出。它将初始样本降为 8，DAgger 收集 2 局、每局最多 8 步，GRPO 更新 2 步，两阶段 TD 各运行 8 局，最终模型从每份归档抽取 256 个棋盘并更新 2 步。TD 与最终策略的短程开发检查使用 2 局、每局 32 步。评估棋力请使用完整预算与下节的 2,000 步协议。

训练阶段依次为 `sft`、`dagger`、`grpo`、`distill`、`rows`、`td1`、`td2`、`qwen`。`--start` 和 `--stop` 包含指定阶段。显式跳过的阶段默认读取 Release 中的历史中间权重。例如，只用已发布的 TD 教师与棋盘策略重训最后一步。

```sh
python scripts/train_release.py --start qwen --out runs/refit
```

用自己的上一段训练输出继续时，通过 `--source-run` 指向保有 `protocol.json` 和阶段产物的目录。分段命令如下。

```sh
python scripts/train_release.py --stop grpo --out runs/my_llm
python scripts/train_release.py --start distill --source-run runs/my_llm --out runs/my_board
```

每次使用一个新输出目录，并保留前序训练的文件。目录中的 `protocol.json` 记录使用的 GPU、阶段、文件路径及已完成的子命令，各 `*.log` 的首行是可单独重新执行的命令。权重与数据的指纹见阶段目录中的 `train_meta.json` 或 `training.json`。输出目录已经存在时入口会停止，以保护旧结果。

## 在同一批独立种子上比较新训练的策略

下面使用保留的 95000–95199 测试种子。每个模型均运行 200 局，每局上限 2,000 步。两次命令使用相同的 batch、设备和步数上限。第一份 JSON 存有训练前的逐局得分。第二份同时记录训练后得分与配对差值。

```sh
python -m src.benchmark_policy deployed --checkpoint runs/full/distill/policy.pt --device cuda --start-seed 95000 --seeds 200 --max-steps 2000 --batch-size 24 --out runs/full/test_before.json
python -m src.benchmark_policy deployed --checkpoint runs/full/qwen/policy.pt --device cuda --start-seed 95000 --seeds 200 --max-steps 2000 --batch-size 24 --compare runs/full/test_before.json --out runs/full/test_after.json
```

两个部署模型对应单步策略强化前后的比较。若要比较文本模型的 DAgger 与 GRPO，在同一安装环境下运行下列命令。这里沿用文本模型的保留种子 41000–41099。日志分别记录非法输出导致的回退次数。

```sh
python -m src.benchmark_policy old-qwen --checkpoint runs/full/dagger --device cuda --start-seed 41000 --seeds 100 --max-steps 2000 --batch-size 24 --out runs/full/test_dagger.json
python -m src.benchmark_policy old-qwen --checkpoint runs/full/rl --device cuda --start-seed 41000 --seeds 100 --max-steps 2000 --batch-size 24 --compare runs/full/test_dagger.json --out runs/full/test_grpo.json
```
