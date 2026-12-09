# 2048 单步棋盘策略 · 最终部署版

评测时请加载 `results/models/reach2048_single/policy.pt`。这个 TorchScript 模型对四个方向各推演一次滑动，再用经过自我对弈学习的局面价值特征和微调后的 Qwen 动作头选择合法方向。选择动作时只使用当前棋盘和合法方向掩码。

## 输入与输出

输入棋盘为形状 `[B,4,4]` 的 int64 张量，格值取 0、2、4、8 等实际面值。掩码为形状 `[B,4]` 的 bool 张量，依次对应上、右、下、左。每个棋盘返回一个整数方向编号 0 至 3。终局掩码全为假时返回 −1。

```python
import torch

policy = torch.jit.load("results/models/reach2048_single/policy.pt", map_location="cpu").eval()
board = torch.tensor([[[2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]])
legal = torch.tensor([[False, True, True, True]])
with torch.inference_mode():
    print(policy(board, legal).item())
```

## 复评

上述单步调用只需要 PyTorch。整局复评采用 Python 3.12、PyTorch 2.7.1、NumPy 2.5.5、gymnasium-2048 0.1.2。原 GPU 评测使用 PyTorch 2.7.1+cu128。在装有对应 PyTorch 的环境解压本包，从含 `src` 的目录运行以下命令。

```powershell
python -m pip install numpy==2.5.5 gymnasium-2048==0.1.2
python -m src.benchmark_policy deployed --checkpoint results/models/reach2048_single/policy.pt --start-seed 101000 --seeds 200 --max-steps 2000 --batch-size 24 --device cuda --out repeat.json
```

在 CPU 上可将 `--device cuda` 改为 `--device cpu`。每次复评需指定新的输出文件。真实游戏在自然终局或 2,000 步后结束，达到 2048 后继续计分。上面的命令复现本次消融的完整模型组。

## 版本和数据

权重的 SHA-256 为 `c5168d81825061e25709b3ba87b1bcce4ff16587bffbb768f0b00092eb4524d6`。同目录的 `model.json` 记录训练权重来源，`LICENSE` 为随权重提供的 Apache 2.0 许可证。先前冻结评测在种子 95000–95199 上达到 2048 共 182/200 局，逐局数据见 `experiments/reach80/td_after.json`。本次独立消融结果另行交付，使用种子 101000–101199。

环境基于 Quentin Deschamps 的 gymnasium-2048 0.1.2（MIT 许可），项目的 `TileEnv` 包装整数棋盘、动作掩码和游戏统计。权重保留经微调的 Qwen2.5-0.5B-Instruct 解码器块。[规则引擎](https://github.com/Quentin18/gymnasium-2048) · [Qwen 基座](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
