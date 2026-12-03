# MemoryPlatform 组件映射与迁移边界

本文件是 T16 的当前组件清单。T0–T15 历史卡片不改写，T16–T21 已完成迁移、独立服务化和最终验收。T22 已完成五仓 submodule 基线，T23/T24 已完成同步与热窗口，T25 已完成独立数据流水线，T26 已完成 fleet 协同，T27 负责总验收，详见 [repository-split.md](repository-split.md)。

## 组件与依赖方向

| 组件 | 目标目录 | 当前来源 | 运行时依赖 |
| --- | --- | --- | --- |
| Memory Kernel | `memory-kernel/` | `memory-kernel/` | 独立 Python 包、独立 MCP/embedding/Milvus/AGFS，不依赖 RPent/DSH |
| RPent 本体 | `embodiment/rpent/` | `embodiment/rpent/` 下的 `rpent`、`robots`、`resources`、`toolkits`、`calibration_tools`、`requirements`、`tests`、`pyproject.toml` | 仅通过 MCP 使用记忆 |
| DSH 接入 | `integrations/dsh/` | DSH MCP patch、episode-writer、远程 smoke | 仅通过 MCP 使用记忆 |
| 契约 | `contracts/` | `memory_kernel/contracts`（源文件）及根目录镜像 | 版本化 schema，不形成源码依赖 |
| 部署 | `deploy/compose`、`deploy/process`、`deploy/packaging`、`deploy/models` | Compose、本地进程、发布打包和模型支撑文件 | 只依赖组件发布产物 |
| 第三方运行件 | `third_party/` | AGFS、musl、uv 及许可证 | 保留来源、版本和许可证 |
| RPent 文档 | `embodiment/rpent/docs/` | RPent Sphinx 文档与组件使用指南 | 随本体组件维护 |
| 跨组件测试 | `tests/e2e/` | T14/T15 E2E、部署 demo、真实 embedding 双路径联调 | 可组合组件，不进入业务实现 |
| 第三方运行件 | `third_party/` | AGFS、musl 及许可证 | 保留来源、版本和许可证 |

`docs/`、`tasks/` 和 `tools/` 分别保存架构、历史任务卡与仓库级工具。根 `release.yaml` 固定组件和 embedding 兼容版本；根 `Makefile` 的 `test`、`lint`、`e2e`、`package` 分别执行联合测试、静态检查、真实双路径联调和进程/Docker 发布包构建。

## 两条调用路径

```text
DSH → 远程 Memory MCP → 独立 canonical/Milvus/embedding
RPent → loopback Memory MCP → 本地 canonical/Milvus Lite/本地 embedding
```

本地 MCP 不等于访问远端 DSH。狗端离线语义检索必须有本地 embedding；没有 embedding 时只能降级到 `memory_grep`、任务卡或 Flash。`--profile` 支持 `full` 与 `edge`；edge 强制 loopback 和本地 Milvus Lite，不启动 AGFS，写入追加 outbox 且禁止 merge。

## 生成物与敏感文件排除清单

下列内容不作为组件源码迁移或提交：

- `memory.env`、`kimi.env`、cookie、token 和任何真实凭据；
- `logs/`、PID、运行 transcript、临时报告和调试输出；
- `data/` 中的 canonical 运行数据、Milvus、mem0、outbox 和 DSH session 数据；
- `.venv/`、`.python/`、`.uv-cache/`、`node_modules/`、Python 缓存；
- `model.safetensors` 与其他模型权重、Docker 镜像归档和临时 wheel/image archive；
- 开发机绝对路径、临时 workaround 和官方 `deepseek-harness` checkout。

模型配置、分词器、处理器和脚本可以随部署件提供，但 `model.safetensors` 始终由操作员独立提供。canonical 数据只能在明确的迁移/备份流程中处理，不能作为构建输入打包。

## 迁移任务顺序

| 卡片 | 工作 |
| --- | --- |
| T16 | 组件清单、基线、忽略规则和根验收入口 |
| T17 | Memory Kernel 独立组件与版本化契约 |
| T18 | RPent 本体目录迁移和调用边界 |
| T19 | DSH 接入、部署件和狗端轻量部署 |
| T21 | Memory 服务完全独立与 DSH/RPent 双路径联调 |
| T20 | 全量验收、发布和清理 |

每张卡片使用独立分支和 PR，不改变旧 MCP 接口或机器人提示词。迁移完成后，根目录不再包含 RPent 专属假设或开发机路径。
