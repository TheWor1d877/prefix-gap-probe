# prefix-gap-probe

量一件事：**前缀缓存里中间缺了一块块，后面那些块被一起作废，代价有多大。**

## 现象

vLLM 的前缀缓存按块记，块哈希是链式的，父块哈希参与子块哈希计算。命中查找从第 0 块往前走，遇到第一块缺失就停，后面那些块即使还在缓存里也不算数。

vLLM 0.34.0 把这条假设写在了代码注释里（`vllm/v1/core/single_type_kv_cache_manager.py:797-805`）：

> longest run of cached full blocks from the start. A missing block implies every later block misses too (chained hashes).

链式哈希约束的是「怎么把哈希算出来」，不约束「谁在缓存里」。块 k 缺失不影响块 k+1 的哈希可算，也不影响块 k+1 已经登记在缓存索引里。所以「中间缺一块、后面全在」这个状态是能表达出来的，查找停在第一处缺失是取舍，不是数据的必然。

多轮对话把这个状态变成常态。一段会话的头部每轮都被复用，一直是热的；中间几轮的内容几轮没人碰，先被逐出；末尾是刚写的，还是热的。等下一轮来要整段前缀时，头和尾在、中间没了。原生路径于是把后面那些还在的块一起作废，全部重算。

## 量什么

三个数：

| 数 | 口径 |
|---|---|
| 浪费 token | 原生路径作废、实际仍在缓存里的 token 数 |
| 作废占比 | 真实负载里被中间缺失作废的 token 占请求 token 的比例，以及缺失位置分布 |
| 跳段后剩余 | 若允许越过缺失块取用驻留段，重算量降到多少 |

前三者对应三张表：构造场景表、真实负载统计表、端到端对照表。

## 仓库放什么

```
prefix-gap-probe/
├── README.md
├── LICENSE
├── .gitignore
├── measure/                测量脚本
│   ├── bitmap_stats.py      位图统计器：一张位图算出四个指标
│   ├── construct_scenario.py CPU 构造场景：造出中间缺一块的状态
│   ├── replay.py            trace 回放与逐请求统计
│   └── report.py            出表
├── scripts/
│   └── fetch_lmsys_chat_1m.py  取数并转成轨迹格式
└── results/                 三张表与逐请求原始读数
```

**不放跳段补丁本体。** 表格里第三行的跳段读数是由位图推导出来的（缺失块重算、驻留段直接取用），不是跑补丁跑出来的。评审要复现现象，装个 vLLM 就够，不需要任何补丁。

## 怎么算的

### 位图口径

位图第 i 位对应绝对块号 i，字节内低位在前，长度 `ceil(n_blocks/8)`。

| 指标 | 算法 |
|---|---|
| 连续命中块数 | 从块 0 起连续为 1 的长度 |
| 影子命中块数 | 驻留块总数 − 连续命中块数 |
| 浪费 token | 影子命中块数 × 每块 token 数 |
| 缺失段 | 位图里连续为 0 的区间 |

原生语义等价于把位图截到连续前缀再统计，所以「原生读数」与「跳段读数」出自同一张位图，两者可比。

### 构造场景

vLLM 的块池 `BlockPool.cache_full_blocks` 用 `blocks[num_cached_blocks:num_full_blocks]` 切片登记块，哈希下标跟着切片走。两次调用就能造出「块 0、1 驻留，块 2 缺失，块 3..99 驻留」：

- 第一次 `num_cached_blocks=0, num_full_blocks=2` → 登记块 0、1
- 第二次 `num_cached_blocks=3, num_full_blocks=100` → 登记块 3..99

之后原生 `find_longest_cache_hit` 只命中 2 块，缺 2 块的原生读数就是 98 块重算；跳段读数是 1 块重算。

### 真实负载

公开多轮对话数据，喂进容量受限的块池。逐请求记四个指标，原生臂与跳段臂用同一套统计口径。

## 数据

用 `AI-ModelScope/lmsys-chat-1m`：100 万条真实世界多轮对话，2023 年 4 月至 8 月在 Vicuna demo 与 Chatbot Arena 收集，21 万独立 IP。字段 `conversation_id` / `model` / `conversation`（轮次数组）/ `turn` / `language`。

```bash
pip install modelscope
python3 scripts/fetch_lmsys_chat_1m.py --out <数据目录>
```

数据集本体不入库，脚本按需下载。轨迹里的 `n_input` 用当档模型的 tokenizer 校准。

## 测量环境

单台 A100 40G，Xeon Platinum 8368Q 4 物理核，15.6 GiB 内存，200 GB virtio 块设备（无 NVMe 控制器），存储读取 2.13 GB/s，重算吞吐 210.7 TFLOPS，干扰系数 1.21。引擎侧 vLLM 0.34.0，Python 3.12。

负载台与引擎在同一台机器上抢 4 个核，跑批时并发压到 2~4，逐轮记录负载台水位，饱和轮次作废。

## 许可

Apache-2.0，见 `LICENSE`。
