# DASE7506 · 2048 单步策略

这个项目训练一个能在真实 2048 环境中选方向的小模型。每次决策只向四个方向各模拟一次滑动，提取落子前的行列价值、六格组合价值、合并收益和首次达成 2048 的奖励，再由微调后的 Qwen 解码块给合法方向排序。六格价值来自 GPU 时间差分（TD）自我对弈。环境负责随机出块、判断终局和计分。

在每局最多 2,000 步的两组独立测试中，同一份冻结权重分别有 **182/200（91%）** 和 **190/200（95%）** 达到 2048。按相同种子运行的上一代棋盘策略分别为 61/200 和 62/200。第二组中，最终模型平均得分 **40,710.24**，平均 **1,895.26 步**。达到 2048 后继续游戏，直到终局或步数上限。[第一组配对结果](experiments/reach80/td_paired.json) · [第二组逐组指标](experiments/final_ablation_20261210/metrics.csv) · [论文 PDF](lunwen/dase7506_report.pdf)

## 1. 准备代码和 Release 文件

论文的 Azul 实验使用独立的训练与评估程序，最终检查点由 ModelScope 分发。[Azul 源码与复现说明](https://github.com/Lyan9145/azul-llm) · [Azul 模型权重](https://www.modelscope.cn/models/Lyan233/Qwen3.5-0.8B-Azul)

使用同一版本的源码与 Release 附件。仓库保存环境、训练和消融源码、测试、论文、逐局结果以及校验清单。大文件按用途拆成以下四个 ZIP。只运行冻结策略复评时，下载 `policy.zip` 即可。完整复现请下载四个 ZIP，保持原文件名，放在仓库根目录下的 `release-assets/`。[项目 Releases](https://github.com/huangxuanqiZora/dase7506-2048-agent/releases)

- `policy.zip` 提供最终与历史部署策略。
- `training-data.zip` 提供教师样本、蒸馏棋盘、训练用访问状态等数据。
- `training-checkpoints.zip` 提供训练父权重、适配器和消融对照需要的检查点。
- `qwen-base.zip` 提供固定版本的 Qwen2.5-0.5B-Instruct 基座、分词器和许可证。从头运行时可离线加载。[上游基座版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

在仓库根目录运行。还原脚本只依赖 Python 标准库，按照 Git 中的清单核对 ZIP 和解包文件的大小及 SHA-256。可以重新执行。同名文件内容不一致时会报告冲突并保留已有文件。[逐文件清单](release-manifest.json)

```powershell
python scripts/restore_release.py --assets release-assets
```

仅复评时用 `python scripts/restore_release.py --assets release-assets --only policy.zip`。如已在别处保存附件，把 `--assets` 换成该目录即可。

## 2. 安装环境

在 Windows PowerShell 中使用 Python 3.12，训练、重拟合消融和原生 TD 计算使用 NVIDIA GPU。本项目的验证配置为 RTX 5070、支持 CUDA 12.8 的 NVIDIA 驱动和 PyTorch 的 cu128 wheel。训练使用 BF16，部署复评使用 FP32。TD 内核由 NVRTC 即时编译。运行可选的 C# 搜索器或完整单元测试时，Windows 需要 .NET Framework 的 `csc.exe`，Linux 需要 C# 编译器和 Mono。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements-llm.txt -r requirements-figures.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

下文使用 `python` 指向上述虚拟环境。PowerShell 可运行 `.\.venv\Scripts\Activate.ps1` 激活，也可直接用 `.venv\Scripts\python.exe` 替换命令里的 `python`。Linux 虚拟环境的解释器位于 `.venv/bin/python`。只复评部署权重可仅安装 `requirements.txt`。CPU 复评可跳过 cu128 wheel 安装并指定 `--device cpu`。[Windows 验证环境的完整依赖版本](docs/environment-windows-cu128.txt)

## 3. 从基础 Qwen 开始训练

解包四个附件后运行。每次使用一个新的输出目录，以便与冻结模型和此前结果逐项比较。

```powershell
python scripts/train_release.py --out runs/full
```

入口依次训练 SFT、采集学生轨迹并做 DAgger、从该 DAgger 权重做 GRPO、蒸馏棋盘策略、拟合行列表、执行两阶段 TD 自我对弈，最后微调 Qwen 排序器并导出 TorchScript。输入是发布的预训练基座和固定训练棋盘。正式预算的两阶段自我对弈共 327,680 局，最后的 Qwen 微调使用 192 次优化更新。各阶段写入独立日志。`runs/full/distill/policy.pt` 是本次训练的棋盘父策略，`runs/full/qwen/policy.pt` 是本次最终策略。并行 TD 的异步更新顺序会影响重训结果。[逐阶段预算、数据来源与续训命令](docs/training.md)

快速验通整条训练链可运行 `python scripts/train_release.py --smoke --out runs/smoke`。该模式实际更新权重并完成导出，训练预算仅用于验证程序。若要从发布的 TD 教师和棋盘父权重重做最后一阶段，可运行 `python scripts/train_release.py --start qwen --out runs/refit-qwen`。

## 4. 复评与训练前后比较

```powershell
python scripts/reevaluate.py --out runs/paired-95000
python scripts/reevaluate.py --start-seed 101000 --out runs/paired-101000
```

每条命令都让旧、新棋盘策略在相同的 200 个种子上各玩一遍。程序保存逐局的 `before.json`、`after.json`，以及包含成功局数、配对达标率差和 95% 区间的 `paired.json`。协议固定为最多 2,000 步、批大小 24，非法动作会使复评失败。第一组种子为 95000–95199，第二组为 101000–101199。可显式指定本次训练得到的两个模型，并换一批种子做新的检验。

```powershell
python scripts/reevaluate.py --before runs/full/distill/policy.pt --after runs/full/qwen/policy.pt --start-seed 660000 --games 200 --out runs/new-seeds
```

仅测最终模型时可直接调用环境评估入口。

```powershell
python -m src.benchmark_policy deployed --checkpoint results/models/reach2048_single/policy.pt --start-seed 95000 --seeds 200 --max-steps 2000 --batch-size 24 --device cuda --out runs/final-only.json
```

集成到其他程序时，用 `torch.jit.load` 加载该文件。输入为实际面值组成的 `int64[B,4,4]` 棋盘和 `bool[B,4]` 合法动作掩码。输出每个棋盘的方向编号，依次为上、右、下、左（0–3）。终局返回 −1。

## 5. 重跑消融和生成论文图

```powershell
python scripts/run_ablation.py --out runs/ablation
python scripts/plot_final_ablation.py --run runs/ablation --out runs/ablation/figures
python lunwen/figures/ablation2048_final.py --metrics runs/ablation/metrics.csv --out runs/ablation/figures/paper.pdf
```

消融入口从原协议复制种子与步数设置，重跑 4 个参考策略、5 个冻结特征对照和 2 个同预算重新微调的模型。11 组共用 101000–101199，合计 2,200 条逐局记录。结果写入 `metrics.csv`、`contrasts.csv`、`episodes.csv` 和 `summary.json`。图表脚本从这次计算的记录生成两页 PDF、300 dpi PNG 和矢量 SVG。中文字体默认读取 Windows 微软雅黑，其他系统可用 `--font` 和 `--bold-font` 指向本机安装、支持中文的 TrueType 字体。

已发布的消融中，保留完整特征时是 190/200；屏蔽四组六格价值后是 0/200，仅屏蔽行列价值时是 166/200。使用同一教师和相同更新次数重新微调，完整特征和移除六格价值的结果分别为 190/200 与 0/200。[消融报告](experiments/final_ablation_20261210/report.md) · [配对差值](experiments/final_ablation_20261210/contrasts.csv) · [论文中的消融图](lunwen/figures/ablation2048_final.pdf)

## 6. 核对发布版本

```powershell
python -m unittest discover -s tests -v
Push-Location games/2048
python -m unittest discover -s tests -v
Pop-Location
```

最终部署文件为 `results/models/reach2048_single/policy.pt`，SHA-256 为 `c5168d81825061e25709b3ba87b1bcce4ff16587bffbb768f0b00092eb4524d6`。核对模型来源、测试范围和干净环境的实际结果请参见[权重谱系](results/models/reach2048_single/model.json)与[发布验证记录](docs/verification.md)。
