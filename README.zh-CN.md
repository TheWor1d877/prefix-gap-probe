# prefix-gap-probe

[English](README.md) | 中文

测量一件事：缓存中间缺一块的时候，服务栈有多少已经算过的前缀没用上。

请求从块 0 往前走，遇到第一个缺失块就停。洞后面的块仍然驻留，也仍然取不到。

![同一份缓存下的两种查找：一种停在缺失块，一种跳过它](docs/lookup.svg)

工作集 0.9 容量下，15.08% 的 prompt token 被重新计算，而它们的块就在缓存里。0.5 容量下这个比例是 62.85%。

## 这件事在测什么

前缀缓存按块存 KV，洞指的是这样一块：缓存没有它，它后面的块却还在。构造场景把缓存摆成这个状态。真实负载会不会出现这种状态，取决于缓存怎么逐出。

仓库里有两个测量：

- 构造前缀：对比原版查找、4 token 细粒度查找、跳过缺失块的查找三者的命中 token 数。跑在 CPU 上。
- 公开多轮对话 trace 回放进限容缓存：统计连续命中、驻留命中、浪费占比，以及缺失落在哪个位置。跑在 CPU 上。

仓库不包含验证件、数据集和逐请求原始读数。验证件是调度器的改动，放在别处；这里只有复现这一现象所需的测量代码。

## 环境

Python 3.12，vLLM 0.34.0。两个测量都跑在 CPU 上。

```bash
python -m pip install -e ".[vllm,transformers,requests,modelscope,test]"
```

已经装了 vLLM 0.34.0 的话，`.[transformers,requests,modelscope,test]` 就够。vLLM 的内部接口在不同版本之间会变，版本对不上时测量代码会直接失败。

## 取数据和生成 trace

```bash
python tools/fetch_lmsys.py
python -m prefix_gap.trace --model Qwen/Qwen3-4B --out traces/trace.jsonl
```

`fetch_lmsys.py` 从 ModelScope 拉公开的 LMSYS-Chat-1M 到 `~/.cache/prefix-gap-probe/lmsys-chat-1m/`。数据不进仓库，使用受其自身条款约束。

`trace.py` 把一个会话当作一个 session，每一轮发一个请求，prompt 是这轮之前的整个会话。`n_input` 用同一个分词器、`add_special_tokens=False` 量出来。请求按轮次交错：先所有 session 的第一轮，再所有第二轮。数据没有时间戳，`t_ms` 是固定步长，不是真实到达时间。

仓库里的结果用的是这组参数：

```bash
python -m prefix_gap.trace \
  --model Qwen/Qwen3-4B \
  --scan-lines 3000 \
  --sessions 200 \
  --max-prompt-tokens 8192 \
  --step-ms 1000 \
  --seed 42 \
  --out traces/trace.jsonl
```

产出是 200 个会话、950 个请求、587924 个输入 token。`--scan-lines` 限定从多少行缓存里抽样，`--sessions` 是挑多少个会话。换其他参数会得到另一份 trace，结果不可比。trace 带数据集原文，`.gitignore` 排除 `traces/`。

结果来自 Qwen3-4B 的分词器。换分词器会改变 `n_input`，回放数字不再可比。离线时把 `--model` 指向本地的分词器目录。

## 构造前缀

```bash
python -m prefix_gap.constructed --out results
```

块大小 16，前缀 100 块。三个 fixture：

- `tail`：预热 1604 token，缓存 100 个完整块外加末尾 4 token 的不满块，重放 1607 token。只有末尾不满一个块。
- `gap`：预热 1600 token，缓存 100 块里的 99 块，从 0 数起的块 1 缺席，重放 1600 token。中间缺一整块。
- `gap_tail`：预热 1604 token，缓存与 `gap` 相同的块，另加末尾 4 token 的不满块，重放 1607 token。中间有洞，末尾也不满一块。

结果：

| fixture | 原版命中 | 细粒度命中 | 跳过命中 | 原版重算 | 细粒度重算 | 跳过重算 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tail` | 1600 | 1604 | 1604 | 7 | 3 | 3 |
| `gap` | 16 | 16 | 1584 | 1584 | 1584 | 16 |
| `gap_tail` | 16 | 16 | 1588 | 1591 | 1591 | 19 |

完整表格、fixture 构造与指标定义在 [results/constructed.md](results/constructed.md)。

`gap` 与 `gap_tail` 上缺失的是块 1，所以原版查找只命中块 0，另外 98 个驻留块白白放着。细粒度命中在这两行等于原版，不是运行出错。细粒度只会在连续命中之后、首个缺失块内部做延伸；块 1 是整块缺失，内部没有边界可延伸，而末尾那 4 token 在洞后面，仍然够不着。跳过缺失块的扫描才能把它们拿回来。

细粒度那一档直接调用上游的 `find_longest_cache_hit`，哈希单位为 4、对齐 4。单 KV group 的引擎要求哈希单位等于块大小，所以它不是可用的引擎参数，表里不能把它写成开关。

## trace 回放

```bash
python -m prefix_gap.replay \
  --trace traces/trace.jsonl \
  --model Qwen/Qwen3-4B \
  --out results
```

回放按顺序发 trace，块大小 16，哈希单位 16。容量取工作集的 0.5、0.75、0.9。工作集是 trace 涉及的完整块哈希去重后的数量，所以容量是相对值，不是某张卡上的块数。

两种缓存模型：

- `prefix_pool`：真实 vLLM 块池，按 vLLM 的释放顺序与空闲队列逐出。这是对照。
- `independent`：容量固定的块集合，满了之后随机选一块逐出。代表外部 KV 层。

结果：

| 容量/工作集 | 原版命中 | 跳过命中 | 浪费占比 | 带中间洞的请求 |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 165488 | 445456 | 62.85% | 324 |
| 0.75 | 284064 | 467072 | 39.18% | 154 |
| 0.9 | 402592 | 474080 | 15.08% | 48 |

`prefix_pool` 在任何容量下都没有中间洞、没有浪费。原因是链式哈希：一块只有在它前面每一块都注册过时才会被找到。请求按序到达，LRU 只能把前缀截短，不会留下后面还有驻留块的洞。这个 0 是对照结果，不是说这份负载没有成本；它说明普通 HBM 块池自己不会产生这种洞。

`independent` 把块当独立对象逐出，所以中间可以留洞，而洞后面的块仍然驻留。均匀随机逐出是一个中立假设：不偏头部、中间或尾部，也不对应任何具体产品。真实外部层的逐出策略不同，绝对值会变；这一列回答的是，一旦洞出现在中间，原版查找会损失多少。第一个缺失块后面还有驻留块，这条请求才算带中间洞；只在末尾截断的请求不算，那里原版没有可用东西可丢。

0.9 容量下浪费占比 15.08%。这个数够不够支撑一个提案，是 RFC 要论证的事；仓库不设阈值。完整表格、位置分布与连续段长度分布在 [results/replay.md](results/replay.md)。

## 目录

```
prefix_gap/bitmap.py       块位图统计
prefix_gap/pool.py         vLLM 块池和查找封装
prefix_gap/constructed.py  构造前缀测量
prefix_gap/trace.py        会话转 trace
prefix_gap/replay.py       限容回放
tools/fetch_lmsys.py       数据集下载
results/                   聚合结果
docs/lookup.svg            上面那张图
tests/                     测试
```

代码、注释、测试与结果文档用英文。

## 测试

```bash
python -m pytest -q
```

真实分词器那一项由 `PREFIX_GAP_TOKENIZER` 控制：不设就跳过，设了就运行：

```bash
PREFIX_GAP_TOKENIZER=Qwen/Qwen3-4B python -m pytest -q
```

## 限制

- trace 是 200 个会话的样本，不是完整数据集；换样本得到另一个数。
- 数据没有时间戳，请求间隔固定。回放是串行的，没有并发和批处理。
- `independent` 用均匀随机逐出。真实外部层的策略未知，绝对值取决于它；`prefix_pool` 的 0 是结构性质，不是同一口径的另一读数。
- 构造 fixture 用连续整数 token，没有真实分词器，隔离查找行为。
- 离线回放数的是 cache-reachable token，不是 GPU 时间。
- 跳过缺失块时每一段各自取回，各付一次传输与索引成本。仓库只数 token，不把分段成本折进收益。
