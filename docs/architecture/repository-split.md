# MemoryPlatform 多仓库与 submodule 设计（T22–T27 规划）

状态：**T22–T27 均已完成**。四个组件目录均为 submodule，当前使用本地 bare
remote 和相对 URL；独立组件测试、干净 clone、真实双路径、同步、热窗口、lake 回流、
fleet 晋升/撤销和完整发布构建均已通过。SAM3 的真实 GPU 推理仍需在具备 CUDA 版
torch 与 sam3 包的环境单独验收。本设计对应旧 T9–T12 的功能，不改写历史任务卡。

## 1. 仓库数量与职责

建议使用 **5 个仓库**：1 个集成仓和 4 个组件仓。这个数量既能保持 RPent
上游边界，也避免把不同发布周期、不同技术栈的组件永久捆在一起。

| 仓库 | submodule 路径 | 独立职责 | 不得承担 |
| --- | --- | --- | --- |
| MemoryPlatform 集成仓 | 当前根仓库 | `.gitmodules`、部署、契约镜像、跨仓 E2E、任务卡、发布清单 | 机器人、记忆或流水线的业务实现 |
| Memory Kernel | `memory-kernel/` | canonical、MCP、embedding、同步、热窗口、fleet、冻结 | import RPent/DSH；数据处理流水线语义 |
| RPent-core | `embodiment/rpent/` | 机器人、规划器、动作原语、现有 Memory MCP 客户端钩子；跟踪 `RLinf/RPent` upstream | 同步、快照、fleet、lake、embedding 服务 |
| Memory DSH Integration | `integrations/dsh/` | DSH patch、TypeScript writer、DSH 配置与接入测试 | 记忆仲裁、同步或索引业务实现 |
| Memory Data Pipeline | `data-pipeline/` | `/lake/`、ingest/dedup/annotate/export、血缘与精选回流 | merge、可信度、任务卡和 `episodes__*` 直写 |

不再继续拆分为 6 个或更多仓库：embedding 与同步属于 Memory Kernel 的同一发布
单元；契约是组件发布物，不单独成仓；AGFS、Milvus、uv 是第三方运行依赖，
不 fork 成内部组件仓。

## 2. 目标目录

```text
MemoryPlatform/
├── .gitmodules
├── memory-kernel/          # gitlink：独立仓库、独立 pyproject
├── embodiment/rpent/       # gitlink：RPent-core，跟踪 RLinf/RPent upstream
├── integrations/dsh/       # gitlink：独立 DSH 接入仓库
├── data-pipeline/          # gitlink：独立数据处理仓库
├── contracts/              # 各组件版本化契约的只读镜像
├── deploy/                 # 只组合组件发布产物
├── docs/  tasks/  tools/
├── tests/e2e/              # 跨仓验收，不进入组件业务实现
├── third_party/
├── release.yaml            # 仓库 URL、版本和不可变 commit SHA
└── Makefile
```

组件内的契约源文件随组件仓库和发布包维护；根 `contracts/` 只能由发布工具同步，
不能手工形成第二套定义。Data Pipeline 拥有自己的 lake schema，不复用 Episode
或 `episodes__*` 字段语义。

## 3. 依赖方向

```text
RPent ─────────────── loopback MCP ─────────────┐
                                                ▼
DSH Integration ───── remote MCP ───────► Memory Kernel
                                                ▲
Data Pipeline ─ curated episode / admin MCP ────┘
        │
        ├── AGFS /lake/ 与 Milvus lake__*
        ├── HTTP embedding / SAM3（独立进程）
        └── 不 import RPent、Memory Kernel 或 DSH
```

- Memory Kernel 不 import 任何其他组件源码。
- RPent 与 DSH 只依赖 `MEMORY_MCP_URL`、token 和版本化 MCP 契约。
- Data Pipeline 只通过 MCP 回流精选 Episode；原始资产和 lake 索引由自己管理。
- outbox 同步进程属于 Memory Kernel，不属于 RPent，也不属于 DSH writer。
- 集成仓可以组合组件做 E2E，但不能通过 `PYTHONPATH` 把组件变成进程内库。

## 4. RPent 修改上限

| 卡片 | 对 RPent 的允许修改 |
| --- | --- |
| T22 | 仅仓库位置和 submodule 元数据；保持现有行为与测试 |
| T23 | **无生产代码修改**。Memory Kernel 同时读取现有 JSONL outbox 和 RPent 断连时生成的单文件 JSON outbox |
| T24 | **无生产代码和提示词修改**。热窗口在 Memory Kernel 内裁剪 |
| T25 | **无生产代码修改**。SAM3 只通过独立 HTTP 服务调用 |
| T26 | **无生产代码和提示词修改**。fleet 检索与来源标注由 MCP 结果提供 |
| T27 | 只允许合入已独立评审的兼容性修复；不得夹带上述功能实现 |

若发现 RPent 现有 MCP 钩子确有 bug，应在 RPent 仓库单独开 PR，附回归测试，
合入后再更新 submodule SHA；不得在集成仓保存补丁文件或私货分支。

## 5. submodule 管理规则

1. 每个组件先在自己的仓库提交、测试并合入，再由集成仓更新 gitlink。
2. `release.yaml` 同时记录组件版本、仓库 URL 和不可变 commit SHA；禁止发布时跟随浮动分支。
3. 开发使用 `git submodule update --init --recursive`；发布包只使用这些固定 SHA 的构建产物。
4. 组件仓库各自拥有测试、依赖锁和版本；集成仓只负责跨仓兼容矩阵和发布验收。
5. 不在 submodule 中提交 token、模型权重、运行数据、临时 wheel/image archive 或开发机绝对路径。
6. 历史迁移可用 `git subtree split` 或等效方式保留组件历史；不以丢失历史的一次性复制代替。
7. 合入顺序：组件 PR → 组件主分支 → 集成仓更新 gitlink/契约/部署 → 跨仓 E2E → 集成仓 PR。

## 6. 卡片划分与依赖

| 新卡片 | 对应旧功能 | 主要仓库 | 依赖 |
| --- | --- | --- | --- |
| T22 | 五仓拆分与 submodule 基线 | 全部，仅迁移 | T20/T21 已验收 |
| T23 | T10：outbox 上行、快照下行 | Memory Kernel | T22 |
| T24 | T9：热数据窗口 | Memory Kernel | T23 |
| T25 | T11：数据处理流水线 | Memory Data Pipeline | T22 |
| T26 | T12：多本体 fleet 协同 | Memory Kernel | T23、T24 |
| T27 | 跨仓发布、上游合入与总验收 | 集成仓 | T23–T26 |

T23 与 T25 可并行；T24 使用 T23 的快照格式；T26 复用同步与热窗口；
T27 不新增业务功能。
