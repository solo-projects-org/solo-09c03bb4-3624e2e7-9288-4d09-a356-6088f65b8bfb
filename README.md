# 商品搜索 CTR 分片梯度单步训练 API（FastAPI + CPU PyTorch · float64）

面向“同一商品在不同分片上的梯度可能相互抵消”的场景，提供一个**单步训练 API**：
预置商品向量，接收样本分片、学习率、全局裁剪阈值和“暂存梯度行数上限”；
按商品合并梯度 → 全局 L2 范数裁剪 → 一次 SGD。所有数值路径均为 **CPU、`torch.float64`**。

- 框架：FastAPI 0.115 + Uvicorn 0.34 + Pydantic 2.10 + PyTorch 2.5.1（CPU 版）
- 启动：Docker Compose（`api` 服务 + 可选 `demo` 一次性演示服务）
- 试跑证据：`docs/demo-output.txt`（API 演示 32/32 项检查通过）、
  `docs/pytest-output.txt`（50 项测试全部通过）、
  `docs/equivalence-output.txt`（8 组两路等价场景全部通过）

---

## 1. 做成的功能

| # | 需求 | 实现 |
|---|------|------|
| 1 | FastAPI + CPU PyTorch 单步训练 API | `app/main.py`、`app/engine.py`，torch CPU float64 张量运算；`GET /docs` 交互式文档 |
| 2 | 预置商品向量 | 启动即按固定种子生成 `6×4` float64 商品矩阵（seed `20261208`，`0.5*randn`）；`GET /state` 读取，`POST /state/reset` 可改 seed/尺寸 |
| 3 | 接收分片、lr、裁剪阈值、暂存行数上限 | `POST /train/step`，字段 `shards / lr / clip_threshold / max_staged_rows`（兼容 `learning_rate`、`clip_norm`、`maxStagedRows`、`pid` 等别名） |
| 4 | 样本 = 商品 ID + 查询向量 + 0/1 标签 | `SampleIn{product_id, query, label}`，兼容 `productId/query_vector/q/y/click` 等 |
| 5 | 点积作 logit | `z_i = P[pid_i] · q_i`（float64） |
| 6 | BCE 按**全步样本**求均值 | `L = (1/M) Σ_i BCE_with_logits(z_i,y_i)`，`M` 为所有分片样本总数；梯度分母统一为 `M`（有测试证明“样本翻倍而均值梯度不变”） |
| 7 | 先按商品合并梯度 | 解析梯度 `G_j = (1/M) Σ_{i:pid_i=j} (σ(z_i)−y_i) q_i`，流式按 pid 合并 |
| 8 | 再按全局 L2 范数裁剪 | 在完整 `[N,D]` 梯度矩阵上求全局 L2（未出现商品行为零行，不影响范数），系数 `c=min(1, τ/‖G‖₂)`，所有行同系数 |
| 9 | 一次 SGD | `P_new = P − lr · c · G`，仅提交一次；步号 `step += 1` |
| 10 | 只容得下一行梯度也算完 | 有界暂存表容量 `K≥1`；满员且遇到新商品时先把暂存行 flush 进合并累加器再放行，`K=1` 正确完成（单测 + 演示 + 等价检查三重验证） |
| 11 | 回报裁剪前范数 | 响应 `grad_norm_before_clip`（另附 `pre_clip_norm` 等别名），以及 `grad_norm_after_clip / clip_coef / clip_applied` |
| 12 | 回报暂存梯度峰值行数 | `peak_staged_rows`（暂存表同时存在的最大行数，恒 ≤ `max_staged_rows`），另给 `flush_count` |
| 13 | 回报求梯度时读取样本次数 | `sample_reads`，由 `CountingSampleReader` 在每条样本被读入梯度pass时自增，恰等于样本总数；另给 `shard_sample_counts` |
| 14 | 整批参考 vs 分片训练同初值、均 float64、误差 ≤1e-9 | `POST /train/compare` 同一份初值分别跑**全批物化参考（PyTorch logits/BCE + 闭式梯度补偿合并）**与**有界分片合并**，返回 `comparison.norm_abs_diff / max_param_abs_diff / match`；离线脚本 `scripts/check_equivalence.py` |
| 15 | 计算失败/非有限值退回整步 | 路由在锁内快照 `(P, step)`；任何异常或 `NaN/Inf`（查询、logit、梯度、更新后参数）都恢复快照，返回 `ok:false, rolled_back:true`；`/predict` 与 `GET /state` 仍是更新前的步号与点击概率 |
| 16 | Docker Compose 启动 | `Dockerfile`（`python:3.11-slim` + `torch==2.5.1+cpu`）、`docker-compose.yml`（`api` 带 healthcheck；`demo` profile 跑演示） |
| 17 | 不等长分片梯度抵消 + 2e16 回归 + 字段范围回滚的 API 演示 | `demo/demo_api.py`（纯标准库，32 项断言）、`examples/curl_walkthrough.sh`、`docs/demo-output.txt` 实测记录 |

### 关键语义说明：有界暂存合并算法

```
stage   : 有序 dict[pid -> 补偿累加行]，容量 K（“暂存梯度表”）
merged  : dict[pid -> 已 flush 的补偿累加行之和]（不受 K 限制的全局合并累加器）
对每条样本（单遍读取，reads += 1）：
    c = (sigmoid(P[pid]·q) - y) * q          # float64
    if pid 在 stage:        stage[pid] 补偿累加 c
    elif len(stage) < K:    stage[pid] = 以 c 初始化的补偿累加
    else:                   flush(stage -> merged); stage.clear(); stage[pid] = c
    peak = max(peak, len(stage))
结束后 flush 剩余 stage；G[pid] = (total+compensation)[pid] / M
```

**为什么必须补偿求和（2e16 回归的根因）**：朴素 float64 加法在大小数之间会静默丢项，
`1e16 + 1.0 == 1e16`。暂存容量只有 1 行时，商品 0 的 `+1e16` 先被 flush 进合并器，
随后 `-1e16` 与两条小贡献（各 +1）在暂存行里相加：`-1e16 + 1 + 1 == -1e16`，
再与合并器里的 `+1e16` 合并得到 0——于是接口报成功、商品向量却原地不动。
所有暂存行、合并器与分片原始和都改用逐元素 **Neumaier（Kahan–Babuška）补偿求和**，
且 flush 时把对方的 `total` 与 `compensation` 分别并入（不能先 `value()` 再相加，否则
修正量会被再次舍入丢掉）。结果与样本顺序、分片切分、暂存行数上限（含 K=1）全部无关。

**整批参考路径的顺序无关性**：原先参考路径直接用 PyTorch autograd 反传，其按商品
汇聚本质是 `index_add` 式顺序累加，在 1e16 量级下同样顺序敏感（同一批样本重排后
会得到 0/1/2 三种结果）。现参考路径仍一次性物化全批样本、用 PyTorch 计算 logits 与
mean BCE，但梯度取闭式解 `(σ(z)−y)·q` 并用同一个补偿累加器按商品合并，保证两路
在任意重排下都得到相同的 0.4 与 −0.25。

**原字段（float32）数值范围防护**：原始暂存/分片字段为 float32。即使全部计算已在
float64 完成，分片的**原始（未平均）按商品梯度和**仍必须落在 float32 有限范围内：
单条贡献越界在读取时即拒绝；单条不越界但分片累加和越界在分片收尾时拒绝。
此时即便全批 float64 梯度因跨片抵消而有限，`/train/compare` 也返回计算错误（HTTP 400），
`/train/step` 返回整步回滚，步号、向量与预测保持原值。

分片边界只用于统计 `shard_sample_counts` 与 `shard_partials_raw`（每个分片内各商品的**原始贡献和**，未除以 `M`），暂存表跨分片共享同一个 `K` 上限——即一次请求一个有界暂存过程。

### 取消演示的构造（不等长 [1, 5]）

用预置 `P[0]` 构造与其前两维严格正交的 `q* = [P[0][1], −P[0][0], 0, 0]`，
则 `P[0]·q* = 0`（float64 下 `a*b + b*(−a)` 精确为 0），`σ(0)=0.5`：

- 分片 1（1 条）：pid 0、`q*`、`y=0` → 贡献 `+0.5 q*`
- 分片 2（5 条）：首条 pid 0、`q*`、`y=1` → 贡献 `−0.5 q*`，与分片 1 **精确抵消**；其余 4 条是 pid 1/2/3 的填充样本

因此合并后 `G_0 = 0`（实测范数 `0.000e+00`），而全步范数来自其他商品。
这正对应题目所述“同一商品跨分片梯度相互抵消”：**必须先按商品在全步范围内合并、再做一次全局裁剪和一次 SGD**；
若按分片各自求均值/各自更新，抵消关系会被分片归一化和多次更新破坏。

### 2e16 回归场景（暂存上限两行降到一行后“报成功但向量不更新”）

从两个一维**零向量**商品出发（`/train/compare` 用 `initial_products: [[0.0],[0.0]]`），
`lr=1`、`clip_threshold=0.25`、`max_staged_rows=1`：

- 分片 1：商品 0、查询值 `2e16`、**未点击**（logit=0，σ=0.5 → 贡献 `+1e16`）；商品 1、零查询
- 分片 2：商品 0、查询值 `2e16`、**已点击**（贡献 `−1e16`）；两条商品 0、查询值 `2`、未点击（各贡献 `+1`）

商品 0 的原始贡献和为 `1e16 − 1e16 + 1 + 1 = 2`，全步 `M=5`，故均值梯度
`G_0 = 2/5 = 0.4`，**裁剪前全局范数 = 0.4**；裁剪系数 `0.25/0.4 = 0.625`，
一次 SGD 后**商品 0 新值 = `0 − 1·0.625·0.4 = −0.25`**。

修复前朴素累加在 K=1 下把两个 +1 吞掉（范数变 0、向量不动）；修复后无论重排样本、
改变分片切分（含单片）还是暂存只留一行，整批参考与分片训练两路的裁剪前范数都为
`0.4`、商品 0 新值都为 `−0.25`，两路绝对误差均不超过 `1e-9`（引擎层对 5! 种排列
× 4 种切分 × 3 种容量做了全组合测试）。

### 字段范围防护（全批梯度有限也要报错/回滚）

若某分片的**原始**按商品梯度和超出原 float32 字段的有限范围
（`finfo(float32).max ≈ 3.4028e38`），例如两片各放查询 `1e39` 的未点击/已点击样本
（单片原始和 ±5e38 越界，而全批 float64 均值梯度恰好抵消为 0、完全有限）：

- `POST /train/compare` → HTTP 400，`ok:false`，错误信息含 `field range`；
- `POST /train/step` → HTTP 200 操作结果体，`ok:false, rolled_back:true, committed:false`，
  快照恢复后步号、商品向量与 `/predict` 的 logits/概率全部保持更新前原值。

---

## 2. API 契约

所有请求/响应均为 JSON；数值在服务端以 float64 计算，JSON 中为 double 字面量。
交互式文档：服务启动后 `http://localhost:8000/docs`。

| 方法 | 路径 | 作用 |
|------|------|------|
| GET | `/health` | 健康检查（含当前步号、dtype、device） |
| GET | `/` | 服务与端点清单 |
| GET | `/state?include_vectors=true` | 当前步号、预置配置与商品矩阵 |
| POST | `/state/reset` | 重置预置向量与步号（body 可空；`seed/n_products/dim/scale`） |
| POST | `/predict`（别名 `/query`） | 用**当前已提交**参数返回 `step`、`logits`、`probabilities` |
| POST | `/train/step` | 核心：有界分片合并 → 裁剪 → SGD 提交；失败回滚 |
| POST | `/train/compare` | 同初值双路径等价校验（只读，不改服务状态；可传 `initial_products` 指定公共初值） |

### `POST /train/step` 请求

```json
{
  "shards": [
    [ {"product_id": 0, "query": [0.2606, -0.5574, 0.0, 0.0], "label": 0} ],
    [ {"product_id": 0, "query": [0.2606, -0.5574, 0.0, 0.0], "label": 1},
      {"product_id": 1, "query": [0.35, -0.25, 0.15, 0.10], "label": 1} ]
  ],
  "lr": 0.1,
  "clip_threshold": 0.05,
  "max_staged_rows": 1,
  "include_vectors": true
}
```

响应关键字段（成功，HTTP 200）：

```json
{
  "ok": true, "committed": true, "rolled_back": false,
  "step_before": 0, "step": 1, "step_after": 1,
  "num_shards": 2, "num_samples": 3, "shard_sample_counts": [1, 2],
  "product_ids_seen": [0, 1], "distinct_products": 2,
  "grad_norm_before_clip": 0.092281325792473,
  "grad_norm_after_clip": 0.04999999999999999,
  "clip_coef": 0.541821, "clip_applied": true,
  "peak_staged_rows": 1, "sample_reads": 3, "flush_count": 2,
  "loss_before_update": 0.697033246367549,
  "click_probs_before": [0.5, 0.5, 0.71...],
  "click_probs_after": ["..."],
  "shard_partials_raw": [ {"0": ["..."]}, {"0": ["..."], "1": ["..."]} ],
  "merged_gradients": {"0": ["..."], "1": ["..."]},
  "products_after": [[...6×4...]]
}
```

失败（未知商品 ID、维度不符、`NaN/Inf`、内部计算异常等）同样返回 **HTTP 200** 的操作结果体，
状态已回滚：

```json
{ "ok": false, "committed": false, "rolled_back": true,
  "step": 1, "step_before": 1, "step_after": null,
  "error": {"type": "StepComputationError",
            "message": "product_id 99 at sample position 1 is out of range [0, 6)"} }
```

> 纯 schema 错误（缺字段、`lr<=0`、`max_staged_rows<1`、`label∉{0,1}`）由 Pydantic/FastAPI 返回 422，
> 不会触碰状态；语义/数值失败走上面的 200 + 回滚体。

### `POST /train/compare` 响应要点

```json
{
  "ok": true, "tolerance": 1e-9,
  "common_initial_products": [[...]],
  "reference_whole_batch": {"grad_norm_before_clip": 0.09228..., "products_after": [[...]], ...},
  "sharded_bounded_staging": {"grad_norm_before_clip": 0.09228..., "peak_staged_rows": 1,
                              "sample_reads": 6, "products_after": [[...]], ...},
  "comparison": {"norm_abs_diff": 1.388e-17, "max_param_abs_diff": 0.0,
                 "norm_match": true, "params_match": true, "match": true}
}
```

---

## 3. 启动方式

### 方式 A：Docker Compose（题目要求的交付方式）

```bash
# 构建并后台启动 API（仅 api 服务；demo 在 profile 中，不会随 up 启动）
docker compose up -d --build
docker compose ps
curl -s http://localhost:8000/health          # {"status":"ok",...,"dtype":"float64"}
# 交互式文档：浏览器打开 http://localhost:8000/docs

# 运行自带的 API 请求演示（容器内通过服务名访问 api，自动等待 healthcheck）
docker compose --profile demo run --rm demo

# 或在宿主机直接跑纯标准库演示（无需安装任何 Python 依赖）
python3 demo/demo_api.py --base-url http://localhost:8000

# 停止
docker compose down
```

也可以用 curl 走一遍主流程：`bash examples/curl_walkthrough.sh`。

镜像基于 `python:3.11-slim-bookworm`，安装 CPU 版 `torch==2.5.1+cpu`（来自
`download.pytorch.org/whl/cpu`）与固定版本 Web 依赖；Compose 中 `api` 配置了
healthcheck、端口 `8000:8000` 与默认预置参数（可用 `CTR_SEED/CTR_N_PRODUCTS/CTR_DIM/CTR_SCALE` 覆盖）。

### 方式 B：本机直接运行（已在本交付沙箱实测）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-torch-cpu.txt     # CPU torch 2.5.1+cpu
pip install -r requirements.txt               # fastapi/uvicorn/pydantic
./scripts/run_local.sh                        # = python -m uvicorn app.main:app --port 8000

# 另开终端：
pip install -r requirements-dev.txt
pytest -q                                     # 50 passed
python scripts/check_equivalence.py          # 两路 1e-9 等价检查
python3 demo/demo_api.py
```

---

## 4. 实测结果（2026-12-08，本沙箱真实试跑）

环境：Linux x86_64 / Python 3.11.2 / 8 核 / 15 GiB；
`torch 2.5.1+cpu`、`fastapi 0.115.6`、`pydantic 2.10.4`、`uvicorn 0.34.0`、`httpx 0.28.1`、`pytest 8.3.4`。
以与 Dockerfile `CMD` 相同的命令 `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1` 启动真机服务。

### 4.1 自动化测试与数值核对

- `pytest -q`：**50 passed**（引擎等价性、K=1 合并正确性、补偿求和与跨 flush 残差保留、
  2e16 回归的排列/分片/容量全组合不变量、裁剪、只读商品不更新、float32 字段范围防护、
  NaN/Inf/越界/维数/空步/非法超参、API 提交与计数、坏 pid 与 NaN 回滚、
  回滚后继续训练、别名、422、`/query` 别名）。记录：`docs/pytest-output.txt`。
- `scripts/check_equivalence.py`：8 组场景（取消场景 K=1/2/16 + 5 组随机不等长分片，
  容量 1/2/3/7/64，裁剪阈值 0.03~10 覆盖不裁剪与强裁剪）**全部 PASS**：
  - 两路现已共用同一补偿累加器，取消场景 `|Δnorm| = 0.0`、`max|ΔP_new| = 0.0`；
  - 随机场景 `|Δnorm| = 0.0`、`max|ΔP| = 0.0`，远小于 `1e-9`；
  - 取消后 pid 0 的合并梯度 L2 = `0.000e+00`；
  - 所有张量 dtype 均为 `torch.float64`。记录：`docs/equivalence-output.txt`。

### 4.2 在线 API 演示（`demo/demo_api.py`，对运行中的 uvicorn）

**32/32 项检查全部通过，退出码 0**，完整记录：`docs/demo-output.txt`。关键实测数字：

| 环节 | 实测结果 |
|------|----------|
| 预置 `P[0]` | `[0.5574, 0.2606, 0.4173, -0.1972]`，‖P[0]‖₂=0.769181 |
| 正交取消查询 | `q*=[0.2606, -0.5574, 0, 0]`，`P[0]·q* = 0.000e+00` |
| 两片 pid0 原始贡献和 | `[0, 0, 0, 0]`（float64 精确抵消） |
| `/train/compare` 裁剪前范数（参考/分片） | `0.092281325792473 / 0.092281325792473` |
| 1e-9 核对 | `|Δnorm|=0.0`，`max|ΔP_new|=0.000e+00`，`|Δloss|=0` → `match=true` |
| 裁剪（阈值 0.05） | `clip_coef=0.541821`，`clip_applied=true` |
| K=1 计数 | `peak_staged_rows=1`、`sample_reads=6`、`shard_sample_counts=[1,5]` |
| 正式 `/train/step` | step `0→1`，范数/系数与 compare 完全一致，pre-update mean BCE `0.697033246367549` |
| 坏 pid（99）步骤 | HTTP 200，`ok=false, rolled_back=true`，`product_id 99 ... out of range [0,6)` |
| 回滚后 `/predict`（pid1 探针） | step 仍为 **1**，概率 `0.47931472925189766` 与失败前**逐位相同** |
| NaN 查询步骤 | `rolled_back=true`，`non-finite value encountered in query ...`，step 仍为 1 |
| 后续有效步骤（K=2） | step `1→2`，`peak_staged_rows=2`，`sample_reads=5`，范数 `0.111290718327608` |
| 续训后 `/predict` 探针 | step=2，概率变为 `0.4798224218654433`（训练确实恢复） |
| 2e16 回归（零向量、K=1） | 两路裁剪前范数均 `0.4`、商品 0 新值均 `-0.25`，重排为单片后不变，`match=true` |
| float32 字段越界（±1e39 两片抵消） | compare HTTP 400 报 `field range`；step 回滚，步号/向量/预测保持原值 |

另外实测：扩展别名（`productId/queryVector/click_label/learningRate/threshold/max_staged_row_count`）
请求成功；`examples/curl_walkthrough.sh` 退出码 0，其中 compare `"match": true`、坏 pid `"rolled_back": true`；
`/docs` 与 `/openapi.json` 均 200，OpenAPI 列出全部 8 条路由。

---

## 5. 需求逐条对照

1. FastAPI + CPU PyTorch 单步训练 ✅（`app/main.py`、`app/engine.py`，服务以 uvicorn 运行并实测）
2. 预置商品向量 ✅（启动/重置固定 float64 矩阵，`GET /state` 可取）
3. 接收分片/学习率/裁剪阈值/暂存行数上限 ✅
4. 样本三要素与点积 logit ✅
5. BCE 按全步样本均值 ✅（全局 `M` 分母；专门测试覆盖）
6. 先按商品合并、再全局 L2 裁剪、一次 SGD ✅（顺序在代码与测试中固定）
7. 仅一行容量也算完 ✅（K=1 flush 策略 + Neumaier 补偿求和；单测/接口/演示/离线脚本四重验证）
8. 回报裁剪前范数、峰值暂存行数、读取样本次数 ✅（三个字段均在成功响应与 compare 中）
9. 整批参考与分片训练同初值、均 float64、误差 ≤1e-9 ✅（本场景实测误差为 0；`/train/compare` 可复跑；两路均顺序无关）
10. 失败/非有限值退回整步；步号与点击概率保持更新前结果 ✅（快照恢复 + `/predict` 验证 + 演示第 6/7/10 节）
11. Docker Compose 启动 ✅（`Dockerfile` + `docker-compose.yml` + demo profile）
12. API 演示不等长分片梯度抵消、2e16 回归与字段范围回滚 ✅（`demo/demo_api.py` 32/32，附实测记录）
13. 2e16 大小数吞没问题修复 ✅（补偿求和；任意排列/分片/容量下范数 0.4、商品 0 新值 −0.25，误差 ≤1e-9）
14. 分片原始梯度和超出原 float32 字段范围即失败 ✅（即使全批梯度有限：compare 计算错误、step 回滚保状态）
15. 交付前核对改动并试跑、写清功能/结果/余项 ✅（本文件 + `docs/` 证据 + 测试）

---

## 6. 目录结构

```
/workspace
├── Dockerfile                  # CPU torch + FastAPI 镜像
├── docker-compose.yml          # api 服务（healthcheck）+ demo profile
├── requirements.txt            # fastapi/uvicorn/pydantic 固定版本
├── requirements-torch-cpu.txt  # torch 2.5.1+cpu（CPU 索引）
├── requirements-dev.txt        # + httpx/pytest
├── .dockerignore / .gitignore
├── app/
│   ├── main.py                 # FastAPI 路由、锁、快照/回滚编排、compare
│   ├── engine.py               # float64 数学：补偿求和、全批参考、有界暂存合并、字段范围防护、裁剪、计数
│   ├── models.py               # Pydantic  schema 与多别名兼容
│   └── state.py                # 进程内商品矩阵/步号/锁/重置
├── tests/
│   ├── test_engine.py          # 引擎与数值不变量（含 2e16 全组合与 float32 越界）
│   └── test_api.py             # HTTP/回滚/别名/续训/2e16 端到端
├── scripts/
│   ├── check_equivalence.py   # 两路 1e-9 离线核对（8 场景）
│   └── run_local.sh            # 本机 uvicorn 启动脚本
├── demo/
│   └── demo_api.py             # 纯标准库端到端演示（32 项断言，也作 Compose demo 服务命令）
├── examples/
│   └── curl_walkthrough.sh    # curl 主流程走查
├── docs/
│   ├── demo-output.txt         # 在线演示真实输出（32/32）
│   ├── pytest-output.txt       # 50 passed
│   └── equivalence-output.txt  # 8 场景等价核对输出
└── README.md                   # 本交付报告
```

---

## 7. 余项与限制（如实说明）

1. **Docker Compose 未在本构建沙箱内实际执行**：该沙箱没有 `docker`/`docker compose` CLI、
   没有 Docker daemon，当前用户为非 root（无 sudo），无法在此构建/启动镜像。
   作为等价试跑，我用与 `Dockerfile` 完全相同的版本号和包索引把依赖装进了独立库目录，
   并以镜像 `CMD` 的同款 uvicorn 命令启动服务完成了全部 HTTP 试跑；
   `docker-compose.yml` 已通过 YAML 解析与服务/端口/profile/healthcheck 结构核对，
   Dockerfile 中两条 pip 安装命令的索引与版本均已在本地成功安装。
   **建议交付环境执行一次**：`docker compose up -d --build && docker compose --profile demo run --rm demo`，
   预期与 `docs/demo-output.txt` 一致（32/32）。
2. 状态为**单进程内存态 + 单 worker + 进程内锁**（与“单步训练 API”定位一致，Compose 只起一个 api 副本）；
   若未来多副本/重启不丢状态，需要把商品向量与步号外置（如卷/数据库），当前未做。
3. 默认预置矩阵的具体数值由固定 seed + torch CPU Generator 决定（不同 torch 大版本的 RNG 若有变化，
   数值会不同）；评测若要独立复现，请先 `GET /state`（默认回传 `products`）取初值，
   或直接用 `POST /train/compare` 的 `initial_products` 传入双方公共初值——该端点正是为
   “两路从同一组初值出发”的核对而设计。
4. 服务未加鉴权、限流与 HTTPS，面向本机/内网评测场景；生产化需补网关与认证。
5. 入参字段做了常见 snake/camel/短名别名兼容；若验收契约使用其他字段名，
   在 `app/models.py` 对应 `AliasChoices` 中增补即可，无需改引擎。
6. 按协作约定未自动创建 git commit；全部交付物位于工作区（`git status` 可见未跟踪的新增文件），
   可由交付流程统一提交。
