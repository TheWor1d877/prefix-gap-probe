# prefix-gap-probe

[English](README.md) | 中文

测量前缀缓存中间缺一块时，服务栈少用了多少缓存。

## 这件事在测什么

前缀缓存按块存。请求进来，连续命中查找从第一块往后走，遇到第一块缺失就停。缓存里如果中间少了一块、后面的块还在，原版查找拿不到后面那些块，只能重算。构造场景可以直接摆出这个状态。真实负载里会不会出现，取决于缓存怎么逐出。

仓库做三组测量：

- 构造前缀，比较原版查找、四 token 细粒度查找、跳过缺失块扫描三种读法的命中 token 数。CPU 可跑。
- 把公开多轮对话 trace 回放进限容缓存，统计连续命中、驻留命中、浪费 token 占比和缺失位置。CPU 可跑。
- 对 OpenAI 兼容服务器回放同一份 trace，量首 token 延迟和 cached token。需要 GPU 服务器。

仓库不含验证件，不含数据集，不含逐请求原始读数。验证件是调度器的改动，不放在这里；这里只放能独立复现现象的测量代码。

## 环境

Python 3.12，vLLM 0.34.0。构造场景和 trace 回放用 CPU；端到端用 GPU。

```bash
python -m pip install -e ".[vllm,transformers,requests,modelscope,test]"
```

如果环境里已经有 vLLM 0.34.0，可以只装 `.[transformers,requests,modelscope,test]`。vLLM 的内部 API 在不同版本之间会变，版本不对时测量代码可能直接报错。

## 取数据和生成 trace

```bash
python tools/fetch_lmsys.py
python -m prefix_gap.trace --model Qwen/Qwen3-4B --out traces/trace.jsonl
```

`fetch_lmsys.py` 从 ModelScope 取公开的 LMSYS-Chat-1M，缓存写到 `~/.cache/prefix-gap-probe/lmsys-chat-1m/`。数据不进仓库，使用时遵守数据集自己的条款。

`trace.py` 把一个 conversation 当一个 session，第 k 轮发一个请求，prompt 是截至该轮的全部对话文本。`n_input` 用同一份 tokenizer 实测，`add_special_tokens=False`。请求按轮次优先交错：先发所有 session 的第一轮，再发第二轮。数据没有时间戳，`t_ms` 按固定步长生成，不是真实到达时间。

仓库里的结果用下面的参数生成：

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

得到 200 个 session、950 个请求、587924 个输入 token。`--scan-lines` 限定从缓存前多少行里抽样，`--sessions` 是抽中的 conversation 数。换参数会得到不同 trace，结果不能直接对比。trace 里有数据集原文，`.gitignore` 已经排除 `traces/`。

结果用 Qwen3-4B 的 tokenizer 生成。换 tokenizer 会改变 `n_input`，回放数字不能直接对比。离线环境把 `--model` 和端到端的 `--tokenizer` 指向本地 tokenizer 目录。

## 构造前缀

```bash
python -m prefix_gap.constructed --out results
```

块大小 16，前缀 100 块。三个 fixture：

- `tail`：预热 1604 token，缓存 100 个满块加尾部 4 token 的部分块；重放 1607 token。只有尾部不满一块。
- `gap`：预热 1600 token，缓存除第 1 块（从 0 数）以外的 99 块；重放 1600 token。中间缺一块。
- `gap_tail`：预热 1604 token，缓存除第 1 块（从 0 数）以外的块，另加尾部 4 token；重放 1607 token。中间缺一块，尾部也不满一块。

结果：

| fixture | 原版命中 | 细粒度命中 | 跳过缺失块命中 | 原版重算 | 细粒度重算 | 跳过重算 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tail` | 1600 | 1604 | 1604 | 7 | 3 | 3 |
| `gap` | 16 | 16 | 1584 | 1584 | 1584 | 16 |
| `gap_tail` | 16 | 16 | 1588 | 1591 | 1591 | 19 |

完整表格、fixture 组成和指标定义在 [results/constructed.md](results/constructed.md)。

`gap` 和 `gap_tail` 的缺块在第 1 块，原版只命中块 0，后面 98 块驻留但作废。这两行的细粒度命中等于原版，不是没跑对。细粒度查找只在连续命中之后的第一个缺失块内部往细里探；第 1 块整块不在，块内没有可用的细粒度边界，尾部那 4 token 又在洞后面，查找到不了。所以这两行细粒度没有增益，跳过缺失块才有。

细粒度这一组直接调用上游的 `find_longest_cache_hit`，池的 hash 单位是 4，alignment 是 4。单 KV group 的引擎配置要求 hash 单位和块大小一致，所以这不是一个可用的引擎启动参数，表里也不能把它写成引擎配置。

## trace 回放

```bash
python -m prefix_gap.replay \
  --trace traces/trace.jsonl \
  --model Qwen/Qwen3-4B \
  --out results
```

回放按 trace 顺序发请求，块大小 16，hash 单位 16。容量取工作集的 0.5、0.75、0.9。工作集是 trace 里出现过的不同满块 hash 数，所以容量是一个相对值，不是某台机器的显存块数。

回放跑两个缓存模型：

- `prefix_pool`：真实 vLLM 块池，按 vLLM 的释放顺序和空闲队列逐出。这是对照。
- `independent`：固定容量的块集合，满了以后均匀随机逐出一个块。这是外部 KV 层的替代模型。

结果：

| 容量占工作集 | 原版命中 | 跳过命中 | 浪费占比 | 中间缺失请求数 |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 165488 | 445456 | 62.85% | 324 |
| 0.75 | 284064 | 467072 | 39.18% | 154 |
| 0.9 | 402592 | 474080 | 15.08% | 48 |

`prefix_pool` 这一组在三个容量下都是中间缺失 0、浪费 0。原因在链式 hash：一个块只有前面所有块都登记过才找得到。请求按顺序访问，LRU 逐出只能把前缀截短，造不出“中间缺一块、后面还在”。这个 0 是对照结果，不是“这个负载没有代价”。它说明普通 HBM 块池自己不会产生这种洞。

`independent` 这一组把块当成独立对象逐出，洞可以留在中间，后面的块继续驻留。随机逐出是中性假设，不偏向头、中、尾，也不代表任何具体产品的策略。真实外部层的逐出策略不同，绝对占比会变；这一列回答的是“洞在中间时，原版会少用多少”。表里的“中间缺失请求数”指第一个缺失块后面仍有驻留块的请求；只有末尾被截断的请求不算，那种情况下原版没有丢掉任何能用的块。

0.9 工作集容量下浪费占比 15.08%。是否足以支撑提案，由 RFC 正文判断；仓库不设阈值。完整表格、缺失位置分布和段长分布见 [results/replay.md](results/replay.md)。

## 端到端

端到端要有 OpenAI 兼容服务器。原生这一组这样起：

```bash
vllm serve Qwen/Qwen3-4B \
  --served-model-name qwen3-4b \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --block-size 16 \
  --max-model-len 8192 \
  --port 8000
```

先做预检：

```bash
python -m prefix_gap.e2e \
  --base-url http://127.0.0.1:8000 \
  --model qwen3-4b \
  --tokenizer Qwen/Qwen3-4B \
  --preflight
```

预检读 `/v1/models`，发两次约 1600 token 的同一个 prompt，要求第二次返回的 cached token 大于 0；同时用本地 tokenizer 核对 `prompt_tokens`。prefix caching 没开、prompt token details 没开、模型名不对、tokenizer 对不上，预检会直接指出。

不联网检查 trace：

```bash
python -m prefix_gap.e2e \
  --trace traces/trace.jsonl \
  --tokenizer Qwen/Qwen3-4B \
  --dry-run
```

回放原生这一组：

```bash
python -m prefix_gap.e2e \
  --trace traces/trace.jsonl \
  --model qwen3-4b \
  --tokenizer Qwen/Qwen3-4B \
  --label native \
  --out results/native
```

换一台装了验证件的服务器，用同样的命令跑，只改 `--label patched --out results/patched`。`--label` 只写进输出，不选代码路径；哪一组生效由服务器决定。

聚合结果写到 `<out>/e2e.md` 和 `<out>/e2e.json`，逐请求原始行写到 `runs/e2e-<label>.jsonl`，`runs/` 不进版本库。比较两组时看 cached token 占比、prefill token 数和 TTFT 的 p50/p90。

构造场景的中间洞在离线测。原生 vLLM 的块池按前缀截断逐出，靠发请求摆不出稳定的中间洞；端到端这一层测的是外部层实际产生的洞。两者不要混成一张表。

当前状态：原生组已在 A100 40G 上跑完整份 trace，950 请求、587924 prompt token，cached token 占 98.6%，实际 prefill 7988 token，TTFT 的 p50/p90 是 15.2 和 19.1 毫秒。整份工作集装得进 40G，所以这台服务器不产生中间洞，在同一台机器上跑补丁组会得到相同的数字。补丁组要有容量压在工作集以下的外部层，这一层不在本仓库，端到端的补丁组数字目前不存在。洞的前提单独验证过：外部层容量为 100 段时，一条 100 块的请求命中位图是十块命中、十块缺失、后八十块命中。

A100 40G 跑 Qwen3-4B、8192 上下文够用。`--max-model-len` 要不小于 trace 最大 prompt 加 1，请求要留一个输出 token。仓库这份 trace 最大 prompt 是 5354 token，8192 够。换更大模型或更长上下文时同步改 `--max-model-len`，并保持 trace 的最大 prompt 不超过它。回放是串行的，TTFT 包含在服务器上排队的时间；它不是并发压测。

## 目录

```
prefix_gap/bitmap.py       块位图统计
prefix_gap/pool.py         vLLM 块池和查找封装
prefix_gap/constructed.py  构造前缀测量
prefix_gap/trace.py        对话数据转 trace
prefix_gap/replay.py       限容回放
prefix_gap/e2e.py          HTTP 回放和预检
tools/fetch_lmsys.py       数据集下载
results/                   聚合结果
tests/                     测试
```

README 有英文和中文两份，代码、注释、测试和结果文档是英文。

## 测试

```bash
python -m pytest -q
```

真实 tokenizer 那一项由 `PREFIX_GAP_TOKENIZER` 控制；没设时跳过，设了就跑：

```bash
PREFIX_GAP_TOKENIZER=Qwen/Qwen3-4B python -m pytest -q
```

## 限制

- trace 是 200 个 conversation 的样本，不是全量数据；换样本结果会变。
- 数据没有时间戳，请求间隔是固定值。回放是串行的，不含并发和批处理。
- `independent` 用均匀随机逐出。真实外部层的逐出策略未知，绝对占比依赖策略；`prefix_pool` 的 0 是结构性质，不是同一件事的另一个测量。
- 构造 fixture 用连续整数 token，不经过真实 tokenizer，只隔离查找行为。
- 离线回放统计的是缓存可达 token，不是实际 GPU 耗时；耗时只在端到端那一层量。
- 跳段复用按段取回，每段各自有传输与索引开销。仓库只数 token，不把段开销折进收益。
