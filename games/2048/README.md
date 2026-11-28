# DASE7506 2048 训练环境

这个模块供小组的策略训练代码调用。滑动、合并、随机出块和原始计分由 MIT 许可的第三方 [gymnasium-2048](https://github.com/Quentin18/gymnasium-2048) 执行。本项目提供整数棋盘、有效动作掩码、局数统计、文本模型接口和固定种子的随机基线。

## 快速验证

建议用 Python 3.12。以下命令在 Windows PowerShell 中从解压目录运行。Linux 或 WSL 可将 `.venv\Scripts\python.exe` 换成 `.venv/bin/python`。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe baseline.py --episodes 100 --seed 2026 --max-steps 1000
```

最后一条命令输出 JSON，含汇总数据和每局结果。环境与随机基线可在 CPU 上运行。Windows、Python 3.12 和 NumPy 2.5.5 上的 100 局参考结果为平均 1125.04 分、中位数 1080 分、最大方块 256、达到 2048 为 0 局。

## 训练接口

```python
from baseline import random_policy, run_episode
from tile_rl import TileEnv

with TileEnv(max_steps=1000) as env:
    result = run_episode(env, random_policy(seed=2026), seed=2026)
    print(result)
```

把 `random_policy(...)` 换成 `choose_action(board, info)` 回调即可用同一个评测循环测试其他策略。带对话历史的策略应在每局开始时清空历史。

| 字段 | 约定 |
|---|---|
| `board` | 4×4 NumPy `int32` 数组，`0` 代表空格，其余是方块面值。训练网络可另外使用 `log2` 等编码，单独处理空格。 |
| `action` | 整数 `0=UP, 1=RIGHT, 2=DOWN, 3=LEFT`。返回的有效动作掩码与动作编号顺序一致。 |
| `reward` | 本步合并得分。仅滑动的合法动作也可能得 0 分。提交无效方向会得到 0 分，棋盘保持原状，计入步数。 |
| `terminated` | 棋盘四个方向都无法改变时为真。达到 2048 后可继续玩。 |
| `truncated` | 尚未自然终局但用完步数上限时为真，默认上限为 1000 次动作尝试。 |
| `info` | `action_mask`、本次方向是否改变棋盘的 `action_legal`、累计 `score`、`max_tile`、`reached_2048`、`steps` 和 `no_op_count`。开局时 `action_legal` 为 `None`。 |

`reset(seed=...)` 返回 `(board, info)`。`step(action)` 返回 `(board, reward, terminated, truncated, info)`。任一结束标记为真后，应调用 `reset()` 再开始下一局。训练代码可通过 `env.action_masks()` 获取布尔掩码。接入 [MaskablePPO](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html) 时，可用 `sb3-contrib==2.9.2`，对应的 Stable-Baselines3 版本支持 Gymnasium 1.3。自然终局掩码全为假，截断时掩码仍描述最后观察的有效方向。

## Qwen 文本接口

`tile_rl.text.format_messages(board, info["action_mask"])` 返回聊天消息列表，内容包括棋盘和可选方向。`tile_rl.text.parse_action(response)` 把模型生成的单个英文方向转成整数动作，接受首尾空白和大小写差异。诸如 `I choose LEFT` 的回复会抛出 `ValueError`。评测 Qwen 时应该约定格式错误和选择无效方向的处理方式，并记录两类比例。

若暂未决定模型，建议先用 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) 做推理对照，使用其 chat template，并以 `enable_thinking=False` 验证短方向输出。该接口已用模拟回复测试，实际模型推理和权重训练仍需在训练机上验证。

## 小组联调与评测

1. **先联调一局。** 训练端读取整数棋盘，传入方向，检查奖励和两个结束标记。用 MaskablePPO 时，训练和评测都传入掩码。
2. **先有可比较的结果。** 轻量数值 RL 与随机基线用同一批留出的评测种子和相同步数上限，报告平均分、最大方块分布、达到 2048 的比例和截断率。Qwen 若作为推理对照，也用同一环境和评测口径。示例种子为 2026–2125，调参时使用另一批种子。
3. **为截止日留出余量。** 建议在 DDL 前两天冻结结果、评测种子和仓库版本，前一天复跑关键命令、核对报告和展示材料。实际日期依课程通知填写。

可把本目录整体放进小组仓库，例如作为 `games/2048/`。报告中请注明规则引擎来自 [Quentin18/gymnasium-2048](https://github.com/Quentin18/gymnasium-2048)，固定版本 0.1.2，并说明小组自己实现的接口、评测和策略。
