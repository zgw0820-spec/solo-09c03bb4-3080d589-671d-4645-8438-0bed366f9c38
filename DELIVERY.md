# 交付说明：换档片段稀有度核查（实抽 vs 权重期望 vs 等权期望）

## 1. 需求与交付内容

冷站训练员怀疑某类**换档方向**（如 1 档→2 档）的片段很少被抽到，需要区分：
是轨迹里这类片段本来就少，还是它们的抽样权重太低。本次在既有
“采集 → 四步片段 → 加权抽批 → TD 回写”回放服务上新增了**换档方向逐批核查**
能力，并把网页改成可直接用换档样例入池、抽批、查询。

交付的关键行为（与任务逐条对应）：

1. **抽批后查询**：网页“④ 换档核查”区填写换档前档位、换档后档位、要看的
   最近批数（1..100），点击查询即出逐批对照表；后端对应
   `POST /api/shift-query` 与 `GET /api/shift-analysis`。
2. **窗口上限**：最多保留最近 **100 个有样本的批次**；空抽
   （`waiting_for_data`）不记录、不占窗口；超出后最旧批次被淘汰并计数。
3. **命中口径**：片段中只要有**相邻两步**的 `chiller_mode` 依次等于
   “换档前→换档后”（方向有序），该次抽中即计 1 次；片段内多处命中也只计
   1 次；同一片段在一批中被抽中多次，按抽次**逐次计数**（响应给出
   `hit_draw_positions`）。
4. **逐批三列对照**：
   - `actual_hits`：本批实抽命中次数；
   - `expected_weighted`：按**当批抽中时刻**全部可抽片段的权重计算
     `batch_size × Σ匹配权重 / Σ全部权重`；
   - `expected_equal`：等权期望 `batch_size × 匹配片段数 / 可抽片段数`。
   - 两种期望都以**当批全部可抽片段**为总体，而不是只看本次抽中的样本。
5. **旧批可复核**：每批在抽批锁内冻结完整总体快照（片段 id、当时权重、
   每步档位序列、逐次抽中 id）。之后 TD 误差回写改权重、FIFO 淘汰删片段，
   旧批仍按抽样当时的片段与权重核对（有自动化测试与 HTTP 实测）。
6. **并发与完整性**：批次记录构建并入队在同一把 `RLock` 内一次完成；查询
   只拷贝已入队的不可变记录，抽批与查询可并发，查询永远看不到半成品批次。
7. **清池**：`POST /api/reset` 同时清空批次窗口并把批次号重置为 1，查询从
   空窗口开始（网页“清空缓冲池”按钮同步清空对照表）。
8. **Docker Compose 可启动环境**：原有 `Dockerfile` / `docker-compose.yml`
   保持可用并补充 `.dockerignore`；网页新增换档样例生成器与“一键载入换档
   演示数据”，可完成“入池 → 抽批（含连抽 10 批）→ 查询对照”全流程。

## 2. 改动文件清单

| 文件 | 类型 | 说明 |
| --- | --- | --- |
| `app/replay.py` | 修改 | 新增 `MAX_HISTORY_BATCHES=100`、`mode_key` 档位归一、`PopEntry`/`BatchRecord` 冻结快照；`sample_batch` 抽批时落批次记录；新增 `shift_report` 逐批核算；`reset` 清窗口；`snapshot` 暴露 `batch_history_size`；新增统计项 |
| `app/main.py` | 修改 | 新增 `ShiftQueryRequest` 模型、`parse_mode_param`、`POST /api/shift-query`、`GET /api/shift-analysis`（均带 `elapsed_ms` 与耗时头中间件） |
| `static/index.html` | 重写增强 | ① 区新增“换档后档位/换档起始步”生成参数与“一键载入换档演示数据”（含可选 TD 权重差异制造）；② 区新增“连抽 10 批”；新增 ④ 换档核查区（三指标卡、自动判读、8 列逐批表+合计行、命中位置 title）；抽批后自动刷新已查询的对照表；清池同步复位 |
| `tests/test_shift_analysis.py` | 新增 | 14 个用例：匹配方向/任意相邻对/重复计数、两种期望口径、权重差异、冻结抗回写与淘汰、100 批上限与空批不入窗、reset、参数校验、8 线程并发、API 双入口/校验/空窗口/冻结/页面控件 |
| `tests/`（原 `test_replay.py`） | 未改 | 原有 29 个用例全部保持通过 |
| `pytest.ini` | 新增 | `testpaths=tests`、`pythonpath=.`，保证任意入口都能导入 `app` |
| `.dockerignore` | 新增 | 排除 `.venv/`、缓存、`.git/`、`tests/`、`*.md` 等，缩小构建上下文 |
| `README.md` | 修改 | 补充换档核查接口/口径/网页流程/测试数与实测结论 |
| `DELIVERY.md` | 新增 | 本说明 |

未改动：`app/settings.py`、`app/__init__.py`、`requirements.txt`、
`requirements-dev.txt`、`Dockerfile`、`docker-compose.yml`、`.gitignore`。

## 3. 核心实现位置

- 窗口常量与档位归一：`app/replay.py:38`、`app/replay.py:41`
- 冻结总体/批次记录：`app/replay.py:113`（`PopEntry`）、`app/replay.py:136`（`BatchRecord`）
- 抽批同锁快照与入队：`app/replay.py:352`（`sample_batch`）、`app/replay.py:395`（`_record_batch`）
- 逐批对照核算：`app/replay.py:433`（`shift_report`）
- 清池清窗口：`app/replay.py:686`（`reset`）
- API：`app/main.py:83`（请求模型）、`app/main.py:100`（查询参数档位解析）、
  `app/main.py:199`（POST）、`app/main.py:208`（GET）

## 4. 启动方式

Docker（交付的目标方式）：

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000/
# OpenAPI: http://localhost:8000/docs （新增 /api/shift-query、/api/shift-analysis）
```

本机无 Docker 时的等价运行（本次自测使用，Python 3.11 虚拟环境 + 锁定依赖）：

```bash
python3 -m venv .venv            # 本机 Debian 缺 ensurepip 时用 --without-pip + get-pip 引导
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
.venv/bin/python -m pytest tests -q
```

网页快速复现“轨迹少 + 权重低”：打开页面 → 点“一键载入换档演示数据”
（默认勾选权重差异）→ 批大小设 12 → 点“连抽 10 批” → ④ 区保持
`1 → 2`、最近批数 `10` → 点“查询逐批对照”。剧本为 8 个四步片段：
2 个含 `1→2`（权重 1.0），4 个非目标片段经 TD 回写权重为 5.0，
另 2 个非目标权重 1.0；故每批总体 N=8、匹配 k=2、总权重 W=24、
匹配权重和=2，理论上 `等权期望 = 12×2/8 = 3.0`、
`加权期望 = 12×2/24 = 1.0`。

## 5. 自测记录（本次实际测得）

### 5.1 自动化测试

- 环境：Python 3.11.2，新建 `.venv`，按 `requirements*.txt` 锁定版本安装
  （fastapi 0.165.2 / pydantic 2.14.4 / uvicorn 0.55.0 / pytest 9.2.0 /
  httpx 0.29.0）。
- 结果：**`43 passed, 1 warning`**（原 `tests/test_replay.py` 29 个 +
  新增 `tests/test_shift_analysis.py` 14 个），分别用
  `.venv/bin/python -m pytest tests` 与 `.venv/bin/pytest`（pytest.ini 生效）
  各跑通一次。唯一 warning 是 Starlette TestClient 对 httpx 的既有弃用提示，
  与本次改动无关。
- 关键断言示例：
  - 确定性循环抽批（mock `random.choices` 按 f1..f4 循环）：4 批大小抽 4 次，
    命中 f1/f2 → `actual_hits=2`、`hit_draw_positions=[1,2]`、
    `expected_equal=2.0`、`expected_weighted=2.0`（全 1 权重）；
  - 权重设为 f3/f4=5、f1/f2=1、批大小 12：`expected_weighted=2.0`、
    `expected_equal=6.0`，直接验证两种期望口径不同且总体正确；
  - 小容量缓冲（capacity=40）抽批后回写 TD 并灌入 120 步触发 FIFO，
    旧片段被淘汰（`fragment_detail(1) is None`、`fragments_evicted>=4`），
    旧批仍返回冻结的 N=4、W=4、`expected_weighted=4.0`；
  - 连抽 105 批后窗口恰为 100、`batch_history_evicted=5`，窗口首条 batch_id=6；
    reset 后 `history_size=0` 且新批 batch_id=1；
  - 8 线程（4 抽 4 查，各 60 轮）无异常，所有行满足
    `0 <= actual_hits <= batch_size` 与期望非负。

### 5.2 真实 HTTP 端到端（uvicorn，与 Docker CMD 同款命令）

启动 `.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`
后，用独立脚本 `/tmp/e2e_shift.py` 按网页完全相同的请求序列核对，
**全部检查 PASS**，关键实测数字：

- 8 个演示回合各建 1 片段；4 个 boost 回写全部 `applied`，权重恰为 5.0；
  状态中 4 个片段权重 5.0、4 个为 1.0，目标片段 #1/#2 正是权重 1 的两个。
- 连抽 10 批（每批 12），batch_id 恰为 1..10；每一行不变量全部成立：
  `pool_size=8, matching_fragments=2, total_weight=24, matching_weight=2,
  expected_equal=3.0, expected_weighted=1.0`。
- 窗口合计（120 次抽中机会）：**实抽命中 9 次（7.5%）**，
  **加权期望合计 10.0 次（8.33%）**，**等权期望合计 30.0 次（25%）**；
  每行 `actual_hits` 之和等于 summary 实抽数，`hit_draw_positions` 长度一致。
  实测直观复现了训练员的问题：该方向片段占轨迹 25%（不算绝对罕见），
  但权重只占 8.3%，加权后预期命中降到 1/3，且本次实抽与加权期望吻合。
- 对目标片段 #1/#2 再做 TD 回写（权重→50）后重新查询，旧 10 批的
  `total_weight` 仍为 24、`expected_weighted` 仍为 1.0（冻结生效）。
- GET 别名 `recent_batches=5` 正确返回 batch 6..10；缺参 GET 与
  `recent_batches=101` POST 均返回 422；空窗口查询返回中文提示。
- reset 后查询为空；重新入池 1 个 `[1,1,2,2]` 片段并抽 2 次，新批
  `batch_id=1` 且 `actual_hits=2`（重复逐次计数）。

### 5.3 并发压测（ live server ）

`/tmp/e2e_concurrency.py`：reset + 6 片段后，8 线程共 160 次抽批
（每批 8）与 160 次查询（recent=25）并发，**0 错误**；结束后
`batch_history_size=100`、统计 `batch_history_evicted=60`（160 批留最新
100），所有查询行的等权期望与公式一致。

### 5.4 网页与配置静态核对

- `node --check` 对从 `static/index.html` 抽取的内联脚本（约 15.7k 字符）
  语法检查 **OK**。
- 脚本中引用的 44 个 DOM id 与 HTML 中定义的 44 个 id 一一对应，无缺失。
- `docker-compose.yml` 通过 YAML 解析，服务 `replay`、端口 8000、
  `BUFFER_CAPACITY`、healthcheck 均在；四个锁定依赖在 PyPI 的元数据均
  `requires_python` 覆盖 Dockerfile 的 `python:3.12-slim`（fastapi/uvicorn
  `>=3.11`，pytest/httpx `>=3.10`），且本次已在 Python 3.11 按锁定版本
  实际安装成功。
- `GET /` 经 TestClient 与运行中的 uvicorn 均返回 200 且包含新控件文案。

## 6. 未完成 / 限制（如实说明）

1. **未实际运行 Docker Compose**：本环境没有 `docker`/`docker-compose`
   可执行文件、没有 `/var/run/docker.sock`、也没有容器守护进程（当前会话
   本身运行在容器内且无特权），因此 `docker compose up --build` 无法在
   本机执行。已用与 Dockerfile 完全一致的依赖清单和同款 uvicorn 命令在
   虚拟环境完成运行验证，并核对了 compose/Dockerfile/`.dockerignore`；
   在有 Docker 的机器上按 README 命令即可启动，若构建遇到问题需以真实
   构建日志为准。
2. **未做真实浏览器可视化点击**：环境无 Chromium/Playwright，未截图或
   跑浏览器自动化；已通过 JS 语法检查、DOM id 一致性检查、TestClient
   页面断言，以及与页面 JS 完全同序列的 HTTP E2E 覆盖其调用的全部接口。
   表格渲染、判读文案与自动刷新逻辑建议在浏览器里再人工点一遍。
3. **随机波动**：实抽次数是随机变量，小窗口下会偏离期望（E2E 10 批中
   实抽 9 vs 加权期望 10，属正常）；网页判读已对偏离给出“增加批数”提示，
   核查表本身的期望列是确定性口径，可长期对照。
4. **快照内存口径**：每条批次冻结全量可抽片段的 `(id, weight, modes)`，
   窗口固定 100 批。演示与默认容量下开销很小；若把 `BUFFER_CAPACITY`
   用到 100000 步（约 2.5 万个四步片段）并连续留存 100 批，快照会占用
   百 MB 级内存。当前需求（排查某类换档、最近 100 批）与演示场景足够；
   后续如面向全容量长期运行，可把快照压缩为“相邻档位对 → 匹配片段/权重”
   的紧凑签名（查询方向仍可任意组合，但需枚举档位对）。
5. **档位匹配归一化**：数字档位（JSON 数字、查询参数 `"2"`、`"2.0"`）
   按数值归一比较；带装饰的标签（如 `"2档"`）按字符串精确匹配，不会把
   `1` 与 `"1档"` 视为同一档。网页换档生成器默认使用数字档位，与演示剧本
   和查询默认值一致。
6. 按约定本次**未执行 git commit**（任务未要求）；所有交付物均在工作区。
   初始 git 状态中索引内原有文件呈“已暂存删除”、同名路径为未跟踪文件的
   归档状态，本次改动直接落在工作区文件上。
