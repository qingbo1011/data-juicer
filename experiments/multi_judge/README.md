# 多裁判对照实验

用三个大模型当裁判，判断公开数据 [AgentProcessBench](https://huggingface.co/datasets/LulaCola/AgentProcessBench) 里 Agent 的每一步有没有做错，再用代码和人工标签比对，回答两个问题：

1. 两个裁判意见一致时，是不是更可信？
2. 有分歧再交给第三个裁判，会不会比只用一个裁判更准？

这是一次性的实验脚本，不请求合入上游。分支里还包含两处待合入的改动：打分算子的 `judge_name` 参数，以及汇总、主裁判两个算子。

## 文件

| 文件 | 做什么 | 能看到标准答案吗 |
| --- | --- | --- |
| `setup.sh` | 装环境、放数据、生成题目、跑测试 | — |
| `prepare.py` | 抽题、拆步骤，把裁判输入和答案分成两个文件 | 能 |
| `judge.py` | 让一个裁判判每一步 | **不能** |
| `score.py` | 对答案、算指标、列抽查清单 | 能 |
| `models.py` | 三家模型的接法和报错处理 | 不能 |
| `chatgpt_auth.py` | ChatGPT 套餐授权 | 不能 |
| `judges.json`、`prompt.txt` | 模型、思考程度、价格、提示词 | — |
| `manifest.json` | 题目清单的校验值，保证每台电脑抽到同样的题 | 没有标签 |

运行中产生的内容都在 `work/`，不会提交。

## 安装

先装好 [uv](https://docs.astral.sh/uv/)，然后在仓库根目录运行：

```bash
bash experiments/multi_judge/setup.sh "数据目录"   # 不写数据目录就自动下载，约 40 MB
```

看到“全部就绪”就行。它不调用真实模型，可以重复运行。

## 准备密钥

| 裁判 | 模型 | 怎么准备 |
| --- | --- | --- |
| a | `deepseek-flash` | 在 `~/.config/multi-judge/keys.env` 写一行 `JUDGE_A_DEEPSEEK_KEY=...` |
| b | `gpt-6-luna` | 不用密钥，运行 `chatgpt_auth.py login` 在浏览器授权 |
| c | `claude-sonnet-5-6` | 同一个文件写一行 `JUDGE_C_CLAUDE_KEY=...` |

`keys.env` 的权限要是 `600`。密钥不要发到聊天里，也不要放进仓库。

## 按顺序跑

以下命令都在 `experiments/multi_judge` 目录运行。先设一个简写：

```bash
cd experiments/multi_judge && PY=../../.venv/bin/python
```

**只有带 `--real` 的命令才会调用真实模型。** 不带时只告诉你还剩多少步、大概多少钱。

```bash
# 1. 连通检查：每家发一句短话
$PY chatgpt_auth.py login
$PY chatgpt_auth.py models                      # 没有 gpt-6-luna 就停下来商量
for j in a b c; do $PY judge.py --judge $j --hello --real; done

# 2. 每个裁判先判 5 步，看费用和失败率
$PY judge.py --judge a --split pilot --limit 5 --max-usd 1 --real
$PY judge.py --judge b --split pilot --limit 5 --real
$PY judge.py --judge c --split pilot --limit 5 --max-usd 1 --real

# 3. 试跑 20 题，137 步。前面 5 步不会重跑
$PY judge.py --judge a --split pilot --max-usd 2 --real
$PY judge.py --judge b --split pilot --real
$PY judge.py --judge c --split pilot --max-usd 8 --real
$PY score.py --split pilot

# 4. 人工看过抽查清单、定好预算后，正式跑 A 和 B，1622 步
$PY judge.py --judge a --split formal --max-usd 金额 --real
$PY judge.py --judge b --split formal --real
$PY score.py --split formal

# 5. 上一步显示“分歧有提示作用：成立”，才跑 C
$PY judge.py --judge c --split formal --max-usd 金额 --real
$PY score.py --split formal
```

报告写“可以补一次题”时，把第 4、5 步的 `--split formal` 换成 `--split extra`，三个裁判都跑完，再运行 `score.py --split formal --extra`。**只能补一次。**

## 停下来了怎么办

中断、关机、用量到顶都不丢进度。处理完原因，**原样再运行同一条命令**就会接着跑。

| 提示 | 怎么办 |
| --- | --- |
| ChatGPT 用量到上限 | 等套餐用量恢复 |
| 到了上限 X 美元 | 和付钱的人确认后，调高 `--max-usd` |
| ChatGPT 登录失效 | 重新运行 `chatgpt_auth.py login` |
| 接口返回 400、401、402、403 | 看提示里的原因：参数不对、密钥无效、没钱或没权限。先弄清楚，不要反复重试 |
| 连续 5 步没有有效分数 | 看 `work/runs/试跑或正式/裁判/calls.jsonl` 里模型回了什么 |
| 和这一轮开跑时不一样 | 改过模型或提示词。试跑可以把旧结果目录改名后重来；**正式不能改** |
| 接口返回的模型变了 | 同一轮不能混用两个模型，先停下来商量 |

限流和断网会自动等待重试，不算裁判失败。

## 不能破的规则

- 绝不把标准答案给裁判。`judge.py` 只读 `work/inputs`，字段多一个就报错。
- 试跑不下结论，也不按试跑的准确率挑模型。
- 正式开跑后，提示词、模型、题目、判断标准都不再改。
- 结果不好也照实写。

## 报告里的三种方案

| 方案 | 报告里叫 | 怎么得到结果 |
| --- | --- | --- |
| 单裁判 | 甲（A）、戊（B）、乙（C） | 直接用这个裁判的结论 |
| 双裁判 + 人工 | 丙 | A、B 一致就采用；有分歧的用专家答案当人工结果，所以是这个方案的上限 |
| 双裁判 + 主裁判 | 丁 | A、B 一致就采用；有分歧的用 C |

一批数据只跑一遍，三种方案都从同一份结果里拼出来。

## 怎么算“成立”

| 问题 | 标准 |
| --- | --- |
| 分歧有没有提示作用 | A 和 B 各自在分歧步骤的误判率，都至少是一致步骤的 2 倍 |
| 主裁判有没有让结果更准 | 首错找准率比单裁判 A、B、C 都高，三次检验的 p 都小于 0.025，而且冤枉率不高于三者中首错找准率最高的一组 |

**首错找准率**：裁判指出的第一个错步和人工一致才算找准；全程没错的，裁判也要全判没错。
