# GitHub 提交 6edd76e 的 2048 复现核查

审查对象为 2026-12-10 从公开仓库克隆的 [main 提交 6edd76ea](https://github.com/huangxuanqiZora/dase7506-2048-agent/tree/6edd76ea2c14ac1ca797efdb0936048172323657)。该提交跟踪 17 个文件，含游戏环境、整局评测入口、模型说明和第一批 200 局记录。模型说明指定的 `results/models/reach2048_single/policy.pt` 缺失，按 README 运行时在 `torch.jit.load` 报文件不存在。当次检查未发现发布该权重的分支、标签或 Release。

## 冻结策略实测

以干净克隆为工作目录，使用该提交的所有项目代码，仅通过 `--checkpoint` 指向本地归档权重。文件大小为 107,830,662 字节，SHA-256 与仓库的 `model.json` 一致，为 `c5168d81825061e25709b3ba87b1bcce4ff16587bffbb768f0b00092eb4524d6`。

- 种子 95000–95199：182/200 局达到 2048，平均 39,332.56 分。逐局比较对象是 GitHub 自带的 `experiments/reach80/td_after.json`。
- 种子 101000–101199：190/200 局达到 2048，平均 40,710.24 分。逐局比较对象是本地的消融原始记录，线上提交未收录这批原始记录。

两批均使用此前配置的 RTX 5070 环境、PyTorch 2.7.1+cu128、FP32、每批 24 局、每局 2,000 步上限。400 局的逐局字段全部与对应归档吻合。[GPU 核验记录](verification.json) · [第一批](95000.json) · [第二批](101000.json)

独立安装另用 Windows、Python 3.12.10 的全新 venv，关闭系统和用户 site-packages，从 PyPI 安装[根目录的 requirements.txt](../../requirements.txt)。`pip check` 通过，运行环境中没有 Transformers。该环境使用 CPU 版 PyTorch 和同一权重完成种子 95000 的整局测试，走满 2,000 步，最高方块 4096，得分 45,640。[CPU 原始记录](clean_cpu_95000.json)

## 发布内容

1. **复评最终模型。** 将根目录的 `requirements.txt` 上传。在 GitHub Release 提供已有的[完整部署包](../../experiments/final_ablation_20261210/submission_prep/2048_single_move_final.zip)，并在仓库 README 写明附件位置。解压后，权重应位于仓库根目录下的 `results/models/reach2048_single/policy.pt`。原始权重为 102.84 MiB，超过普通 Git 文件的 100 MiB 限制，也可通过 Git LFS 管理。[GitHub 大文件说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
2. **核对论文消融图表。** 归档的第二批数据包含 11 组各 200 局的逐局记录，可重新计算达标率。[消融结果与逐局数据](../../experiments/final_ablation_20261210/report.md) · [消融图表](../ablation_figures/2048_ablation_figures.pdf)
3. **重新训练或重跑各消融组。** 远端提交缺少训练和消融入口。完整工作区中的关键入口包括 `src/reach_td.py`、`src/reach_td_kernel.py` 与同名 `.cu`、`src/reach_td_qwen.py`、`src/ablate_reach_*.py`，以及这些模块导入的蒸馏和行价值代码。需配套提供完整源码、训练依赖和可用输入或其生成流程。自我对弈使用 `experiments/reach80/value/rows.npy`，最终排序器使用父模型 `experiments/distill_afterstate/best.pt` 和 `td_demo/train.npz`、`direct_dagger_labels/train.npz` 两个训练集。复跑冻结消融还用到 `td_long/best.pt`、`td_qwen_mid/qwen.pt`、旧部署权重和对应实验协议。具体路径与校验值见模型清单和消融协议。本次核查验证了冻结权重的复评，未从头重训。

## 复评命令

安装 Python 3.12，在仓库根目录放好权重和 requirements 后运行。CPU 测试可省略 CUDA 安装行，并将评测参数改为 `--device cpu`。第二批评测将起始种子改为 101000，并使用新的输出文件名。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m src.benchmark_policy deployed --checkpoint results/models/reach2048_single/policy.pt --start-seed 95000 --seeds 200 --max-steps 2000 --batch-size 24 --device cuda --out replay_95000.json
```
