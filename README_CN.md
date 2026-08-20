# ScholarTrace

[English](README.md) | **中文**

> 多源学术论文检索 + LLM 多模型重排，通过 MCP 协议服务于 ChatBox 等 AI 客户端。

## 它做什么

ScholarTrace 接收一份主题文档，从 6+ 学术源检索论文，用多模型 LLM 池排序，最终暴露两个 MCP 工具。

**两个 MCP 工具**：`query`（检索排序）和 `read`（分层论文阅读）。

**Pipeline**：主题解析 → 多源检索 → 去重 → 综合评分 → ModelPool LLM 重排 → 最终论文。

**模型池**：glm-5-turbo(5) → glm-4.7(20) → glm-4.6(20) → deepseek(10) → qwen(10)，自动故障转移和冷却。

**数据源**：OpenAlex、Semantic Scholar、arXiv、DBLP、CrossRef、OpenReview、DeepXiv（可选）。

## 快速开始

### 1. 配置 `.env`

```bash
SCHOLARTRACE_BIGMODEL_API_KEY=<your-bigmodel-key>
SCHOLARTRACE_ACCESS_TOKEN=g203-mcp

# LAN SSE 默认值（脚本自动设置）
SCHOLARTRACE_MCP_TRANSPORT=sse
SCHOLARTRACE_MCP_HOST=0.0.0.0
SCHOLARTRACE_MCP_PORT=8001
SCHOLARTRACE_REMOTE_ACCESS_ENABLED=true

# 可选：DeepXiv
# SCHOLARTRACE_DEEPXIV_TOKENS=token-a,token-b
```

### 2. 启动服务

```bash
./run_scholartrace_mcp_sse.sh        # 启动
./status_scholartrace_mcp_sse.sh     # 查看状态
./stop_scholartrace_mcp_sse.sh       # 停止
```

### 3. ChatBox 连接

把 `<server-ip>` 替换成你的局域网 IP：

```json
{
  "mcpServers": {
    "scholartrace": {
      "url": "http://<server-ip>:8001/sse",
      "headers": {
        "Authorization": "Bearer g203-mcp"
      }
    }
  }
}
```

## MCP 工具

### `query` — 检索与排序

```json
{
  "theme_document": "你的研究主题描述",
  "final_limit": 25,
  "agent_candidate_limit": 200,
  "include_rationale": true
}
```

返回带分数、理由和全文状态的排序论文。

### `read` — 分层论文阅读

```json
{
  "paper_id": "theme-id:paper-id",
  "depth": "fulltext",
  "allow_acquire": true
}
```

深度：`summary` → `sections` → `fulltext` → `direct_evidence`。每个深度诚实返回可用状态。

## 架构

```
主题文档
    │
    ▼
parse_theme（提取查询 + 压缩摘要）
    │
    ▼
fan-out 检索（6+ 数据源，每源 45s 超时，429/5xx 自动重试）
    │
    ▼
去重 → 综合评分（相关性 + 时效性 + 影响力 + 期刊 + ...）
    │
    ▼
ModelPool LLM 重排（多模型故障转移，总超时 180s）
    │
    ▼
最终论文（top 25）
```

流程图：[`docs/architecture/pipeline_flow.md`](docs/architecture/pipeline_flow.md)

设计文档：[`docs/plans/`](docs/plans/)

## 可靠性

- **连接器重试**：6 个数据源全部支持 429/5xx/超时指数退避重试
- **每源超时**：每个数据源 45s 上限，不会互相阻塞
- **查询重试**：所有源返回空时自动重试
- **检索总超时**：300s 整体检索阶段上限
- **模型池故障转移**：LLM 出错自动冷却 + 切换下一模型
- **确定性兜底**：所有 LLM 模型都失败时，综合评分仍然返回论文

## 配置

| 变量 | 默认值 | 用途 |
|---|---|---|
| `SCHOLARTRACE_MCP_TRANSPORT` | `stdio` | 局域网用 `sse` |
| `SCHOLARTRACE_MCP_HOST` | `127.0.0.1` | 局域网用 `0.0.0.0` |
| `SCHOLARTRACE_MCP_PORT` | `8001` | SSE 端口 |
| `SCHOLARTRACE_REMOTE_ACCESS_ENABLED` | `false` | 局域网必须 `true` |
| `SCHOLARTRACE_ACCESS_TOKEN` | | Bearer token |
| `SCHOLARTRACE_BIGMODEL_API_KEY` | | 主 LLM API key |
| `SCHOLARTRACE_AGENT_CANDIDATE_LIMIT` | `200` | 送入 LLM 重排的论文数 |
| `SCHOLARTRACE_FINAL_LIMIT` | `25` | 最终返回论文数 |
| `SCHOLARTRACE_RETRIEVAL_CONNECTOR_TIMEOUT_SECONDS` | `45` | 每源超时 |
| `SCHOLARTRACE_RETRIEVAL_TOTAL_TIMEOUT_SECONDS` | `300` | 检索总超时 |
| `SCHOLARTRACE_AGENT_TOTAL_TIMEOUT_SECONDS` | `180` | LLM 重排超时 |
| `SCHOLARTRACE_DEEPXIV_TOKENS` | | 可选 DeepXiv tokens |

## 部署

### systemd（生产推荐）

```bash
# 复制 unit 模板到 systemd 目录（需要 sudo）
sudo cp scripts/scholartrace-mcp.service /etc/systemd/system/
sudo systemctl daemon-reload

# 启用开机自启 + 立即启动
sudo systemctl enable --now scholartrace-mcp.service

# 检查状态
systemctl status scholartrace-mcp.service
journalctl -u scholartrace-mcp.service -f
```

unit 文件已包含安全加固（`NoNewPrivileges`、`ProtectSystem=full`、`ProtectKernelTunables` 等），且通过 `.env` 文件加载密钥（`chmod 600 .env`）。

### 防火墙放行（如启用了 ufw）

```bash
sudo ufw allow 8001/tcp
```

### 局域网访问

服务监听 `0.0.0.0:8001`。用 `hostname -I` 查询部署机的局域网 IP，替换下面 `<server-ip>`：

```json
{
  "mcpServers": {
    "scholartrace": {
      "url": "http://<server-ip>:8001/sse",
      "headers": {
        "Authorization": "Bearer <your-token>"
      }
    }
  }
}
```

标准 MCP SSE 客户端（Claude Desktop / Cline）的 `GET /sse` 握手已放行，POST 工具调用仍需 Bearer。

### tmux（开发调试）

根目录脚本自动处理 `.env` 加载、传输默认值和错误检查。

```bash
./run_scholartrace_mcp_sse.sh        # 启动
./status_scholartrace_mcp_sse.sh     # 查看状态
./stop_scholartrace_mcp_sse.sh       # 停止
```

### stdio（仅调试）

```bash
SCHOLARTRACE_MCP_TRANSPORT=stdio scholartrace-mcp
```

## 配合使用

- [ScholarAnalysis](https://github.com/BUAAZhangHaonan/ScholarAnalysis) — arXiv 论文下载、解析与聚焦分析 MCP 服务。提供 `get_paper_text`（完整 Markdown 文本）和 `analyze_paper`（按问题聚焦提取）两个 MCP 工具。配合 ScholarTrace 使用，可获取论文全文内容。

## 许可证

MIT
