# RPent 多模态记忆系统重构 · 总体设计

版本：v1.0 ｜ 对应任务卡：`tasks/T0.md` – `tasks/T8.md`

## 0. 背景与目标

RPent 现有记忆系统是一套带 YAML frontmatter 的 Markdown 文件语料库
（`rpent/memory/manager.py`），承担语义记忆（global/task-family 叶子）、
程序性记忆（task-specific 的 audit.json + recipe.jsonl）、证据学
（confidence 晋级、冲突隔离）、HF 分发四项职责。

本次重构在不破坏以上机制的前提下新增两块能力：

1. 多模态情景记忆与向量召回：episode 级记录（任务语言 + 关键帧 +
结果 + 关联知识叶子）向量化，支持"用当前画面反查历史相似场景"；
2. **会话历史与偏好记忆**：TUI/Dashboard 交互、人工 verdict、操作者偏好
的结构化管理与召回。

非目标：不改变 merge 事务语义；不改变 Flash Mode 回放格式；不替换
Markdown 语料的事实源地位。

## 1. 总体架构：三平面

```javascript
┌─ 平面 K：知识语料层（现有，唯一事实源）────────────────────────┐
│  memory/<robot>/{global, task-family, task-specific, results} │
│  + merge 事务 + 可信度晋级 + 冲突隔离 + HF 分发                  │
└──────────────▲────────────────────────────────┬──────────────┘
               │ 派生（可重建）                  │ merge 完成钩子
┌─ 平面 E：多模态情景记忆（新建）─────────────────┴──────────────┐
│  AGFS /frames/：关键帧、overlay（SHA256 内容寻址）              │
│  AGFS /episodes/：episode.json（全量元数据，随语料分发）        │
│  Milvus：向量索引（collection-per-version，partition_key=robot）│
│  embedding_server：Qwen3-VL-Embedding-2B 独立进程              │
└────────────────────────────▲─────────────────────────────────┘
┌─ 平面 S：会话与偏好（新建，mem0 开源实例，向量后端=Milvus）─────┐
│  run_id=cell_tag，user_id=操作者                               │
│  内容：任务指令、TUI 引导、人工 verdict、操作者偏好              │
└───────────────────────────────────────────────────────────────┘
         三个平面统一通过 MCP 工具暴露给 Agentic Planner
```

## 2. 接口契约

### 2.1 MemoryBackend（T0）

```python
class MemoryBackend(Protocol):
    """记忆后端协议。FileSystemBackend 为默认实现。"""

    @property
    def root(self) -> Path: ...

    def authorize_read(self, path: str | Path) -> Path: ...
    def authorize_write(self, path: str | Path) -> Path: ...
    def list_directory(self, path: str | Path) -> tuple[Path, list[str] | None]: ...
    def record_read(self, path: Path, content: str) -> None: ...

    def merge_memory(self, *, cell_tag: str, run_state_dir: str | Path,
                     solved: bool) -> dict[str, Any]: ...
    def rebuild_index(self) -> Path | None: ...
    def validate(self) -> list[str]: ...
    def sync(self, *, remote_repo: str,
             allow_patterns: tuple[str, ...] | None = None) -> Path: ...
```

要点：方法签名与现有 `MemoryManager` 一一对应；`Toolkit.__init__` 与
`prepare_run_memory` 改为消费 `MemoryBackend`；工厂函数：

```python
def get_memory_backend(name: str, **kwargs) -> MemoryBackend:
    # name: "filesystem"（默认）| "agfs"
```

### 2.2 Episode 数据模型（T2）

```json
{
  "episode_id": "libero10_swap_t2_s0_20261110T031500",
  "cell_tag": "libero10_swap_t2_s0",
  "robot": "libero",
  "suite": "libero_10",
  "regime": "swap",
  "task_id": 2,
  "seed": 0,
  "task_language": "pick up the akita black bowl and ...",
  "outcome": "success",
  "confidence": "verified",
  "memory_ids": ["task-family_libero10_swap_t2"],
  "memory_version": "GPT_6_astra_low",
  "embedding_model": "Qwen3-VL-Embedding-2B@2026.10",
  "created_at": "2026-11-10T03:15:00Z",
  "stats": {"elapsed_s": 41.2, "tool_calls": 17, "output_tokens": 0},
  "assets": {
    "first_frame": "agfs://frames/sha256/ab/cd/abcd....png",
    "success_frame": "agfs://frames/sha256/...",
    "failure_frames": [],
    "seg_overlays": ["agfs://frames/sha256/..."]
  }
}
```

约束：

- `episode.json` 全量落 AGFS `/episodes/<memory_version>/<episode_id>.json`，
这是事实源；Milvus 只是它的派生索引；
- 帧一律内容寻址、URI 引用，禁止 base64 内联；
- `outcome ∈ {success, failure, aborted}`。

### 2.3 embedding_server（T3）

独立进程，HTTP RPC，风格对齐 `rpent/robots/components/sam3_server.py`。

```javascript
POST /encode
{ "text": "...", "image_uris": ["agfs://...", "file://..."] }
→ { "vector": [float, ...], "model": "Qwen3-VL-Embedding-2B@2026.10", "dim": 1536 }
```

- 文本与图像编码到**同一向量空间**；
- 提供 `--mock` 模式：输出由输入内容 SHA256 播种的确定性伪随机向量，
维度与真实模型一致（供 CI/无卡环境）；
- 配置项：`--embedding-endpoint`（直连现有服务，优先）、
`--embedding-model-path`、`--cuda-device`。

### 2.4 Milvus 写路径（T4）

- collection 命名：`episodes__<memory_version>`（非法字符转下划线）；
- partition key：`robot`；
- schema：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| episode_id | VARCHAR(128), PK |  |
| vector | FLOAT_VECTOR(1536) | HNSW（全局检索）；任务族内检索用 FLAT |
| robot / suite / regime | VARCHAR(64) | 标量索引 |
| task_id / seed | INT64 | 标量索引 |
| outcome / confidence | VARCHAR(16) | 标量索引 |
| memory_ids | ARRAY\<VARCHAR(128)\> | 回链知识层 |
| episode_uri | VARCHAR(512) | 指回 AGFS episode.json |

- 开发/CI：`milvus-lite` 本地文件；生产：Standalone；
- upsert 幂等：同一 episode_id 重复入库不产生重复记录。

### 2.5 检索工具（T5）

```python
@tool(readonly=True)
def search_episodes(
    query_text: str | None = None,
    current_frame: str | None = None,   # agfs:// 或 file:// URI
    suite: str | None = None,
    regime: str | None = None,
    outcome: str | None = None,
    top_k: int = 5,
) -> ToolResult:
    """语义检索历史情景记忆。返回 episode 摘要 + 帧 URI + 关联 memory_ids。
    召回后必须用 read_text_file 阅读关联知识叶子正文再决策。"""
```

行为：payload 标量预过滤（robot 恒等于当前机器人）→ ANN → 组装 ToolResult
（含 episode_uri 与 memory_ids）。`query_text` 与 `current_frame` 至少给一个。

提示词更新（`robots/libero/prompts/evaluate.py`，单独 commit）：
把"READ MEMORY"段升级为三段式：
① 读 `MEMORY.md` 索引与任务族叶子路径；
② 调 `search_episodes` 用任务语言 + 当前首帧做语义召回；
③ 对召回结果 `read_text_file` 读正文裁决（保留"登记已读文件"的审计要求）。

### 2.6 mem0 平面（T6）

- 部署：mem0 开源 SDK 独立服务进程 `session_memory_server`（HTTP），
向量后端配置为 Milvus（collection：`session_mem__prod`）；
- 作用域：`user_id=<操作者ID>`（缺省 `default_operator`），
`run_id=<cell_tag>`；
- 写入点（仅探索/交互模式）：任务指令提交时、TUI 用户每行输入、
人工 verdict（success/failure）；
- 读取点：`build_planner` 后，用任务语言 `mem0.search()` 召回偏好，
注入 `prompt_vars["operator_preferences"]`，prompt 模板渲染时引用；
- 评测模式：mem0 只读（`--memory-profile hf` 或评测套件运行时禁写）。

```python
@tool(readonly=True)
def recall_preferences(topic: str, top_k: int = 5) -> ToolResult:
    """召回当前操作者的偏好与历史确认习惯。"""
```

### 2.7 冻结与回归（T7）

`tools/freeze_memory_version.py`：

1. 语料目录打 tag（HF revision 或本地 git commit 哈希写入 manifest）；
2. Milvus：`episodes__<version>` 置只读（release + 记录到 manifest）；
3. AGFS：`/episodes/<version>/` 与对应 `/corpus/` 前缀切只读挂载；
4. 生成 `memory/<robot>/_internal/freeze/<version>.manifest.json`：

```json
{
  "version": "GPT_6_astra_low",
  "corpus_revision": "hf:RLinf/RPent-memory@<commit>",
  "milvus_collection": "episodes__GPT_6_astra_low",
  "embedding_model": "Qwen3-VL-Embedding-2B@2026.10",
  "frozen_at": "2026-11-10T04:00:00Z"
}
```

回归：同一 suite/task/seed 用冻结语料连跑两次，`diff` 两次 transcript
（剔除时间戳字段后）必须为空。

### 2.8 知识叶子向量索引（T8，可选）

merge 事务发布叶子后，编码 `frontmatter + 正文首段`，upsert 到
`leaves__<version>` collection；`search_episodes` 之外新增
`search_knowledge(query_text, scope?, kind?)`。检索提示词中的 grep 指引
保留为降级路径。

## 3. 写读路径时序

### 写入（任务结束后）

```javascript
main.py 收尾 → backend.merge_memory()（知识层，现有逻辑）
  → 若 solved 或 explore 模式：触发 episode 入库（异步，异常只记日志）：
      1. 从 output_dir 抽关键帧（首帧/成功帧/失败帧/最近 overlay）
      2. 帧 → AGFS /frames/（内容寻址，已存在则复用 URI）
      3. episode.json → AGFS /episodes/<version>/
      4. embedding_server.encode(task_language, first_frame)
      5. Milvus upsert
  → 交互内容另路写 mem0（add，自动对账）
```

### 读取（规划器）

```javascript
规划开始 → 提示词注入 operator_preferences（mem0）
  → 读 MEMORY.md / 任务族叶子（现有）
  → search_episodes(task_language, 当前首帧)（新）
  → read_text_file 关联叶子（现有强制规约）
  → 规划与执行（现有）
```

## 4. 风险与降级

| 风险 | 缓解 |
| --- | --- |
| AGFS 项目年轻、API 可能变 | 藏在 MemoryBackend 之后，可退回 filesystem |
| embedding 服务不可用 | 检索工具降级为提示词中已有的 grep 路径；episode 仍落 AGFS |
| Milvus 不可用 | 同上；评测链路不依赖向量（向量是增强，不是必须） |
| mem0 开源版功能变动 | 平面 S 与任务记忆物理隔离，摘除不影响主链路 |
| 提示词改动掉点 | T5 提示词单独 commit，git revert 秒级回退 |
## 5. v2.0 架构演进：本体—大脑—数据三方复用（2026-11-22 追加）

背景：T0–T7 已完成并通过测试。部署形态升级为 **DSH（DeepSeek Harness）作为大脑平台、RPent 作为本体 MCP Server**，另新增一套**数据处理系统**处理本体采集的图片等数据。本节定义三方如何复用本记忆系统。

### 5.1 结论

不各自设计，也不共用一个实例：**一套 Memory Kernel 代码包，两种部署形态，底座三处复用**。

- T0–T7 成果整体下沉为独立的 Memory Kernel 服务，对外只暴露 MCP 工具（`search_episodes` / `recall_preferences` / `record_episode` 等）。DSH 与 RPent 都是它的 MCP 客户端，谁也不"拥有"记忆。
- 同一 repo、同一 schema、同一冻结语义，两侧实例仅配置不同。

### 5.2 两种部署形态

| | 记忆内核 · 本体（轻量实例） | 记忆内核 · DSH（完整实例） |
| --- | --- | --- |
| 向量库 | Milvus Lite | Milvus Standalone |
| 数据范围 | 热数据窗口：近 N 日 episode、当前任务族叶子与任务卡 | 全量索引 |
| embedding | 断网降级（本地检索仍可用）；联网委托 DSH 批量补编码 | embedding_server 全量编码 |
| 写入 | **append-only**：本地 episode 写入 outbox 队列 | **唯一写入仲裁**：merge 事务、可信度晋级、冲突隔离 |
| 冻结 | 接收并应用 DSH 下发的冻结快照 | 生成冻结 manifest、发布快照 |

### 5.3 双向同步（不对称）

1. **本体 → DSH：outbox 追加队列**。episode JSON 与帧均为内容寻址（SHA256），重传天然幂等去重；DSH 侧入库后由 merge 事务统一处理冲突。本体永不执行 merge。
2. **DSH → 本体：版本化快照下发**。沿用 §2.7 冻结语义：冻结语料 revision ＋ Milvus collection 导出 ＋ AGFS 前缀快照，本体整包替换热数据窗口。
3. 断网期间本体自治：本地检索 ＋ Flash 任务卡回放；联网后 outbox 追平，DSH 补编码、补索引。

### 5.4 数据处理系统：复用底座，不复用语义

数据处理系统（采集 → 清洗去重 → 标注/切分 → 精选产出）是**流水线**，不是记忆：

- **复用**：AGFS 内容寻址存储（`/lake/` 前缀）、embedding_server、Milvus 集群、episode JSON 模型。
- **隔离**：Milvus 使用独立 `lake__*` 命名空间，与 `episodes__*` / `leaves__*` / `session_mem__*` 逻辑隔离；流水线**不写** merge 事务、可信度、任务卡等记忆语义。
- **回流**：精选 episode 走 T2–T4 既有入库管线进入记忆内核；训练/评测数据集直接喂模型迭代。

### 5.5 命名空间约定（同一 Milvus 集群 / 同一 AGFS 挂载）

| 命名空间 | 用途 | 语义 |
| --- | --- | --- |
| `episodes__*` · `leaves__*` | 记忆平面（K / E） | 版本冻结 · 双实例同步 · merge 仲裁 |
| `session_mem__*` | 偏好平面（S，mem0） | run_id＝cell · user_id＝operator · 评测只读 |
| `lake__*` | 数据处理资产 | 无 merge / 可信度语义 · 流水线专用 |

### 5.6 新增任务卡（衔接 T0–T8）

| 卡 | 内容 | 依赖 |
| --- | --- | --- |
| T13 | 记忆 MCP Server 化（**插队优先**，2026-11-23 用户指定）：FastMCP 薄壳暴露 §5.9 工具面，DSH 经 MCP Client 直连；工具契约与验收见 `tasks/T13.md` | T0–T7 |
| T14 | Memory Kernel 抽包独立部署＋端到端联调（**与 T13 当天连续完成**）：独立 pyproject、compose 四服务、RPent 钩子改 MCP 调用、DSH＋MCP Server＋RPent 联调；部署形态与联调断言见 §5.10、`tasks/T14.md` | T13 |
| T9 | 本体轻量实例：Milvus Lite 配置、热数据窗口裁剪、断网降级路径（暂缓） | T0/T4 |
| T10 | outbox 双向同步：本体追加队列 ＋ DSH 快照下发/应用，幂等性测试（重复投递无变化）（暂缓） | T1/T2/T7 |
| T11 | 数据处理流水线接入：`/lake/` 前缀、`lake__*` collection、精选 episode 回流 T2–T4 管线（可与 T13 并行） | T1/T3/T4 |

当前优先级（2026-11-23）：**T13 → T14（当天连续完成，端到端联调）→ T11（可并行）→ T9/T10/T12（本体侧暂缓，见 §6.6 的 T12）**。

### 5.7 v2.0 下不变的红线

- 语料＝唯一事实源，向量索引与 mem0 全部可重建；
- 写入仲裁只在 DSH，本体 append-only，无分布式双写；
- 评测冻结：语料 revision ＋ collection ＋ AGFS 前缀同时只读，双跑 transcript diff 必须为空；
- 许可证约束不变（禁 AGPL/SSPL，禁 MinIO）。

### 5.8 部署位置与本体侧存储决策（2026-11-22 追加）

**结论：机器狗本体不部署 AGFS**，使用 T1 已有的 LocalFS 降级后端，但目录结构与 AGFS 命名空间逐字同构（`/corpus` `/frames` `/episodes` `_internal/outbox`），帧文件按 SHA256 命名，URI 约定与 AGFS 保持一致。outbox 上行时，本体产生的 URI 在 DSH 的 AGFS 中原样可解析，DSH 侧 ingest 无需感知对端存储实现。

理由：

1. 本体单写者、append-only，无并发协调与多后端挂载需求；
2. 内容寻址只是"文件名＝内容哈希"约定，不依赖 AGFS 运行时；
3. AGFS 语义 grep 依赖向量，edge 的 embedding 本就是降级设计，不值得为此背常驻服务；
4. 边缘算力约束：少一个常驻服务，内存、启动时间、故障面都小一圈。

**重评触发条件**：若未来要求本体离线语义检索本地帧库，再评估本体侧 AGFS 或更轻方案，架构无需推翻。

部署位置总表：

| 组件 | DSH 侧（服务器 / 云端） | 机器狗本体（Jetson 级） | 说明 |
| --- | --- | --- | --- |
| Memory Kernel | 完整实例（profile=full） | 轻量实例（profile=edge） | 同一代码包，仅配置不同 |
| Milvus | Standalone（全量＋ fleet__*） | Lite（本地文件，仅热窗口） | 无本体→Standalone 直连 |
| AGFS | 完整部署（/corpus /frames /episodes /lake） | 不部署，LocalFS 同构目录 | URI 约定保持一致 |
| embedding_server | Qwen3-VL-Embedding-2B（GPU） | 委托 DSH；离线降级 | 待编码项联网后补编码 |
| mem0 | 偏好平面 | 偏好摘要随快照下发 | 规划发生在 DSH |
| RPent（MCP Server） | — | 动作原语 / 观测工具 / Flash 回放 | 对 DSH 暴露 MCP 工具 |
| DSH 大脑 | 规划 / 调度 / 记忆检索 | — | MCP 客户端 |
| merge / promotion | 唯一写入仲裁 | 禁止（调用即抛错） | T9 / T12 验收强制 |
| 数据处理流水线 | ingest/dedup/annotate/export | 只产原始流＋本地环形缓冲 | 经 outbox 通道上传 |
| 冻结工具 | publish_snapshot / check_freeze | apply_snapshot（原子切换） | manifest 格式两侧共用 |

跨域通道（三条）：

- **MCP 主通道**（在线）：DSH 大脑 ⇄ 本体 RPent，任务指令与观测结果；
- **outbox 上行**（联网批量）：本体 `_internal/outbox/*.jsonl` ＋ 帧 → DSH ingest → AGFS `/episodes/<robot_id>/` ＋ 本 robot 分区；原始采集数据另路进 `/lake/`；
- **快照下行**：DSH `publish_snapshot` → 本体 `apply_snapshot` 原子切换热窗口（含偏好摘要）。

记法：重件（AGFS、全量 Milvus、embedding、merge、流水线）全部放 DSH；本体只保留"轻量内核＋同构目录＋outbox"三样；通道上只认 URI 约定，不认存储实现。

### 5.9 记忆 MCP Server 工具面契约（2026-11-23 追加）

T0–T8 的能力通过薄适配层 `memory_kernel/mcp_server.py` 以 MCP Server 形态暴露，DSH 作为 MCP Client 连接。适配层只做参数校验与转发，不含业务逻辑。

工具面（读写分类是安全边界）：

| 工具 | 类型 | 说明 |
| --- | --- | --- |
| memory_list_dir | 只读 | 语料目录导航（对应 T0 list_directory） |
| memory_read_text_file | 只读 | 回链读正文；强制读审计（同 T5 前既有规约） |
| memory_grep | 只读 | 语料正则检索，向量不可用时的降级路径 |
| search_episodes | 只读 | 语义检索（T5）；结果只含摘要＋URI＋memory_ids，不回图像字节 |
| recall_preferences | 只读 | mem0 偏好召回（T6），user_id＝operator |
| get_freeze_status | 只读 | 返回冻结 manifest 与三件套状态（T7） |
| record_episode | 写（admin） | episode 入库（T2–T4 管线，幂等 upsert） |
| merge_memory | 写（admin） | merge 事务（唯一仲裁入口） |
| rebuild_index | 写（admin） | 从语料重建派生索引 |
| freeze_version | 写（admin） | 冻结三件套并生成 manifest |

约定：

- 命名：文件类工具加 `memory_` 前缀，避免与 DSH 自身文件工具冲突；记忆语义工具沿用 T5/T6 原名；
- 传输：Streamable HTTP（`/mcp` 端点），stdio 仅用于本机调试；
- 鉴权：Bearer token 两级（reader / admin），env `MEMORY_MCP_TOKENS="reader:...,admin:..."`；未配置 token 时强制只监听 127.0.0.1 且仅注册只读工具（防误开公网写）；
- 评测红线：`MEMORY_MCP_READ_ONLY=1` 时所有写工具返回结构化错误 `{"error": "read_only_mode"}`，冻结语料对应版本上的写操作另被 T7 properties 二次拦截；
- 启动自检（fail-fast）：Milvus 连通、AGFS/LocalFS 根可读、freeze manifest 可解析，任一失败即拒绝启动并打印缺失项。

### 5.10 Memory Kernel 独立部署（与 RPent 物理解耦，2026-11-23 追加）

原则：**单向依赖、唯一网关、先跑通再抽包**（T13 仓库内先行 → T14 抽包容器化）。

包切分判据：DSH 与本体两侧都需要的进 kernel；与具体机器人 / 仿真器耦合的留 RPent。

| 抽进 memory-kernel（独立 repo ＋ 独立 pyproject） | 留在 RPent 仓库 |
| --- | --- |
| MemoryBackend 协议＋AGFS/LocalFS 后端（T0/T1） | 提示词（robots/libero/prompts/*） |
| episode 模型＋入库管线（T2） | 写入钩子调用点（main.py 收尾，改为 MCP 调用） |
| Milvus 写路径（T4）、search_episodes 实现（T5） | LIBERO 机器人适配、Flash Mode、动作原语 |
| mem0 平面（T6）、freeze 工具（T7） | — |
| mcp_server.py＋冒烟脚本（T13） | — |

依赖纪律：RPent →（MCP over HTTP）→ memory-kernel；kernel 禁止 import rpent；RPent **不安装** kernel 包，对记忆系统的全部依赖＝`MEMORY_MCP_URL` ＋ `MEMORY_MCP_TOKEN` 两个环境变量。

部署形态（DSH 侧一台服务器，docker-compose 起步）：

| 服务 | 端口 | 暴露面 |
| --- | --- | --- |
| memory-mcp-server | 8765 | **唯一对外端口**（Bearer token 网关） |
| milvus | 19530 | 仅 docker 内网 |
| agfs | 内部 | 仅 docker 内网 |
| embedding-server | 8001 | 仅 docker 内网（GPU 机型） |

- 对象存储红线：**禁 MinIO（AGPLv3）**——默认 Milvus Lite 文件卷；确需 Standalone 时对象存储换 SeaweedFS（Apache-2.0，S3 兼容）；
- 数据卷三个：corpus（语料＋episode＋冻结 manifest）、milvus、mem0；冻结操作＝三卷同时快照＋manifest，check_freeze 走 MCP `get_freeze_status` 远程校验；
- 版本钉住：kernel 走 semver，冻结 manifest 增加 `kernel_version` 字段；RPent 只声明所需最低 kernel 版本。

端到端联调拓扑（T14 验收场景）：

```javascript
compose 服务栈（kernel） ←MCP→ RPent（LIBERO demo / mock 任务，写钩子走 record_episode）
        ↑ MCP
   DSH（或 tools/mcp_smoke.py 模拟）：search_episodes 命中 → 回链读正文 → 偏好召回
```

正路径断言：RPent 收尾后 episode 入库可查；DSH 侧检索命中并回链成功。
负路径断言：只读模式写被拒；对冻结版本写入被拒（T7 properties 二次拦截）。

### 5.11 DSH 会话 JSON 独立记忆（2026-11-24 追加）

DSH 普通会话产物不是 Episode，不复用 Episode schema、`assets.first_frame`、`episodes__*` collection 或 `global/` 目录。它在同一机器人记忆边界内使用独立三件套：

| 组件 | 约定 |
| --- | --- |
| canonical JSON | `_internal/agfs/dsh-sessions/<memory_version>/<session_id>/<turn>.json` |
| AGFS URI | `agfs://dsh-sessions/<memory_version>/<session_id>/<turn>.json` |
| Milvus | `dsh_sessions__<memory_version>`，partition_key=robot |

DSH Session schema 至少包含 `session_id`、`turn`、`robot`、`memory_version`、`embedding_model`、`created_at`、`summary`、`payload`、`memory_ids`。`summary` 用于语义检索，`payload` 保留普通会话 JSON 对象。

MCP 工具面新增：

| 工具 | 类型 | 说明 |
| --- | --- | --- |
| record_dsh_session | 写（admin） | 校验并原子写 canonical JSON，随后幂等 upsert；同键不同内容拒绝 |
| search_dsh_sessions | 只读 | summary 语义检索，支持 session_id 过滤与 top_k，只返回摘要和 URI |
| read_dsh_session | 只读 | 按 session_id + turn 回读完整 JSON |

现有 `record_episode` / `search_episodes` 签名不变。`rebuild_index` 同时重建 DSH Session 索引；冻结版本同时冻结 canonical 目录和 collection。写入继续受 admin、全局只读和版本冻结三层约束。部署验收必须走真实 HTTP+MCP 和真实 embedding，不允许用模拟传输或 mock embedding 代替。

### 5.12 MemoryPlatform 组件化与狗端本地记忆（2026-11-26 追加）

仓库演进为中立 `MemoryPlatform/` 组件仓库：`memory-kernel` 独立构建，`embodiment/rpent` 与 `integrations/dsh` 仅通过 MCP 使用记忆，`contracts` 只保存版本化协议，`deploy` 负责 Compose、本地进程与发布件。组件之间不形成源码级运行时依赖，历史 T0–T15 卡片不改写，T16–T20 负责迁移和验收。

狗端采用“轻量实例＋本地调用”而非进程内依赖：

```javascript
RPent → loopback MCP → memory-mcp-server → 本地 canonical / Milvus Lite
                              ↑
                    memory-embedding-server
```

- memory-kernel 与 embedding 都是独立进程，RPent 不 import kernel 或模型权重代码；本地 MCP 不等于访问远端 DSH。
- 狗端需要离线语义检索时，**必须配置本地 Qwen embedding**；没有本地 embedding 只能降级到 `memory_grep`、任务卡或 Flash，不得宣称语义检索可用。
- 狗端保留热数据窗口、LocalFS、outbox 与冻结快照；DSH 负责 merge、全量索引和快照发布。联网后 outbox 上行、快照下行。
- `--profile` 支持 `full` 与 `edge`：edge 强制 loopback MCP 和本地 Milvus Lite，LocalFS 可直接解析内容寻址帧，写入追加 outbox 且禁止 merge；热数据窗口裁剪与快照下发仍由后续任务卡完成。
- 模型支撑文件随部署件提供，`model.safetensors` 始终外置；`QWEN_MODEL_DIR` 指向目录，安装器可在只有权重的目录中补齐支撑文件。

### 5.13 Memory 服务完全独立与双路径调用（2026-11-26 追加）

T21 将独立服务作为最终目标：同一 kernel wheel、schema 和部署件同时支持远端 DSH 与本地 RPent，不为 remote/local 分叉业务实现。

| 路径 | 调用方式 | 数据与 embedding |
| --- | --- | --- |
| DSH → Memory MCP | 远端 `http(s)://<memory-host>:8765/mcp` | 独立服务器 canonical、Milvus、真实 embedding |
| RPent → Memory MCP | 狗端 `http://127.0.0.1:8765/mcp` | 本地 canonical、Milvus Lite、本地 embedding |

两条路径都必须完成实际上传、语义检索和 canonical 回读；reader/admin、只读、冻结和索引重建语义一致。Memory 服务可在没有 RPent/DSH 源码的环境中独立安装、启动、停止、升级、备份和重建。双路径验收由 `tests/e2e/memory_dual_path.py` 执行并纳入 `make e2e`：驱动复制同一进程部署配置到隔离目录，full 启动 AGFS，edge 使用 LocalFS，两者均使用真实 HTTP MCP 与真实 embedding，不得用模拟传输、mock embedding 或单一客户端 smoke 代替。

契约源文件位于 `memory-kernel/memory_kernel/contracts/`，包含 Episode、DSH Session 和 MCP 工具清单；根 `contracts/` 仅作镜像。这些 JSON/YAML 文件随 wheel 和源码包分发，Kernel 测试直接验证真实模型、工具注册、权限与参数一致性，因此不会依赖 RPent 的运行时代码。

### 5.14 五仓拆分与 T22–T27 规划（2026-12-03 追加）

后续功能采用 **1 个 MemoryPlatform 集成仓＋4 个组件仓**：Memory Kernel、RPent、DSH 接入和独立 Data Pipeline，通过固定 commit 的 submodule 组合。T22 负责仓库基线，T23/T24 在 Kernel 完成 outbox 同步与热窗口，T25 在独立流水线完成 lake，T26 在 Kernel 完成 fleet，T27 负责跨仓发布与总验收。

T23–T26 不要求修改 RPent 生产代码或提示词：Kernel 适配既有 outbox，SAM3 走独立 HTTP，fleet 来源通过 MCP 结果返回。T22 已完成四个组件的 submodule 化，T23/T24 已完成同步与热窗口，T25 已在独立 Data Pipeline 完成 `/lake/raw`、内容寻址去重、HTTP SAM3 适配、人工审核、血缘导出和经真实 MCP 的精选回流；当前通过本地 bare remote 和相对 URL 管理。仓库职责、gitlink 规则、合入顺序和逐卡验收见 `docs/architecture/repository-split.md` 与 `tasks/T22.md`–`tasks/T27.md`。

## 6. 多本体协同（多机器狗，2026-11-22 追加）

背景：本体从单机器狗扩展为 N 条机器狗（多智能体）。核心原则：**隔离是默认，共享走晋升，仲裁仍只在 DSH**。v2.0 的 outbox 上行 / 快照下行机制不变，仅按 N 路实例化。

### 6.1 默认隔离

- 每条狗一个记忆域：Milvus `partition_key=robot` 每狗一个分区；AGFS `/episodes/<robot_id>/` 分目录；本体轻量实例只装自己的热数据窗口。
- 狗 A 的原始经验对狗 B 默认不可见，防止单狗偶发失败模式扩散为全 fleet 系统性偏差。
- 本体之间无直连通道；任何跨个体经验流动必须经过 DSH（纪律要求，也是审计点）。

### 6.2 写入：N 路 outbox，分区仲裁

- 每狗维持独立 append-only outbox，联网后各自追平；多狗在同环境采到的相同帧经 SHA256 内容寻址天然去重，只存一份。
- DSH 按 robot 分区入库；merge 事务在**每个分区内独立执行**（锁粒度细化到分区）。

### 6.3 跨个体晋升（多狗唯一新增的核心机制）

将 RPent 原有 confidence 晋级逻辑扩展一个"个体"维度：

| 层级 | 证据要求 | 可见范围 |
| --- | --- | --- |
| robot 私有 scope | 单狗单次 / 多次执行 | 仅该狗分区 |
| fleet 共享 scope | 同类经验在 ≥2 条狗上独立复现成功（类比 verified 的"≥2 个 task"） | 所有同构本体 |
| 异构迁移 | 不自动发生（动作原语与观测空间不同） | 需 DSH 侧人工 / 离线评测验证后人工晋升 |

- 自动晋升前提：`embodiment_id` 相同（同型号机器狗）。
- fleet 共享层使用独立 collection 命名空间 `fleet__*`，与 `episodes__*` / `leaves__*` / `session_mem__*` / `lake__*` 并列隔离。
- 晋升记录保留 `source_robot` 原始出处，可回溯、可撤销（降级回 robot 私有）。

### 6.4 读取：三级作用域（确定性顺序）

1. 本机热窗口（Milvus Lite，断网可用）；
2. 本 robot 全量分区（在线时查 DSH）；
3. fleet 共享层（DSH 代理查询，结果标注 `source_robot`，由规划器自行判断采信度）。

快照下发按狗定制：每狗收到"自己的热窗口 ＋ 与自己当前任务族相关的 fleet 共享层"，不下发全量 fleet 数据（本体算力 / 存储约束）。

### 6.5 评测冻结扩展

冻结单元从 1 个变为 1+N：fleet 共享层 revision ＋ 每狗分区 collection ＋ 各自 AGFS 前缀同时锁定进 manifest；多狗并行评测时每狗独立只读视图；双跑 transcript diff 为空的判据不变。

### 6.6 schema 增量与任务卡

episode / 叶子 schema 新增三个字段：`fleet_id`、`embodiment_id`、`source_robot`（晋升时保留原始出处）。

| 卡 | 内容 | 依赖 |
| --- | --- | --- |
| T12 | 多本体协同：分区隔离验证、fleet 晋升规则（≥2 狗复现 + 同构校验）、按狗定制快照、晋升撤销路径 | T9 / T10 |
