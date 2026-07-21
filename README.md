# LinxiAgent

基于 **RAG + Function Calling** 的智能问答 Agent：本地知识库检索增强回答（PDF / Markdown / 文本），支持 **多模态对话传图**，知识库未命中时可走联网搜索。

演示语料来自八股 / 后端面试资料（见下）；**`data/` 与 `storage/` 均不入库**，需自行准备文档并建索引。

### 数据来源

作者本地演示曾使用 [小林coding](https://xiaolincoding.com/) 系列面试题 PDF（仅作个人学习 / 项目演示），例如：

- 大厂后端面试真题
- Java / C++ / Golang 面试题合集
- Linux + Git、测试开发、消息队列 / 分布式 / 系统设计等分册

资料版权归原作者所有。请自行取得合法来源后放入 `data/`，再提取、建索引；勿将无权分发的原件推到公开仓库。

---

## 架构

```
用户提问（文本 / 图片）
    │
    ▼
  Agent（多轮会话 / 历史截断）
    │  含图 → VISION_MODEL，纯文本 → CHAT_MODEL
    │
    ├─ 可选：查询改写（消解指代）
    │
    ▼
 Function Calling 循环
    ├─ search_knowledge → 本地 RAG
    │       │
    │       ├─ 向量召回（FAISS）
    │       ├─ BM25 关键词召回（可关）
    │       ├─ RRF 融合
    │       └─ Rerank 精排（可关）
    │               │
    │               ▼
    │         Top-K 片段 → Observation → LLM 作答
    │
    └─ google_search → 联网搜索 → Observation → LLM 作答
```

知识入库与对话解耦（PDF 走提取缓存；md / txt 直接读）：

```
data/*.{pdf,md,txt}
  ├─ pdf ──混合提取 / 过滤──► storage/extracted/*.txt ─┐
  └─ md / txt ──────────────────────────────────────────┼─► 切块 → Embedding → FAISS
                                                         │
                              （PDF 缓存可反复 rebuild，不必重解析）
```

---

## 技术栈

| 层级 | 选型 |
|------|------|
| LLM / Embedding / Rerank | OpenAI 兼容接口，**模型在 `.config` 自行配置**（如云端 Embedding、本地小模型网关等） |
| 向量库 | FAISS（`IndexFlatIP` + 本地持久化） |
| 检索增强 | jieba + BM25、RRF、可选 Rerank API |
| PDF | PyMuPDF 文本层优先；低文本页可选 RapidOCR |
| 服务 | 手写 Agent 循环（**非 LangChain**）；CLI + FastAPI Web |
| 可观测 | `storage/traces.jsonl`（耗时 / token / 工具调用） |

---

## 核心功能

- **知识库问答（RAG）**：切块 → Embedding → FAISS；可选 BM25 + RRF + Rerank
- **Function Calling**：`search_knowledge`（本地库）、`google_search`（联网，需配置搜索 Key）
- **多模态对话**：CLI / Web 可传图；含图时自动切换 `VISION_MODEL`（与纯文本 `CHAT_MODEL` 可分开配置）
- **PDF 混合提取**：有文字层直接抽；字符过少再 OCR；页眉页脚 / 水印 / 页码等统计过滤；提取与建索引分离并落盘缓存
- **多会话**：历史落盘；发送时按轮数截断
- **检索评测**：baseline（纯向量）vs 增强链路命中率脚本

> 图文检索（把图片当查询去搜库）尚未做；当前是「对话里看图」，不是多模态 RAG。

---

## 快速开始

环境：Python 3.10+。目录名保持 `LinxiAgent`，从**上一级**用模块方式启动。

```bash
cd LinxiAgent
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate

pip install -r requirements.txt
cp .config.example .config          # Windows: copy .config.example .config
# 编辑 .config：填入 API Key，并按需改 CHAT_MODEL / VISION_MODEL / EMBEDDING_MODEL 等

cd ..

# 自备 pdf/md/txt 到 LinxiAgent/data/ 后：
python -m LinxiAgent.rag.pdf_extract --workers 4 --no-ocr   # 大 PDF 建议先跑
python -m LinxiAgent.rag.rebuild                            # 建索引（耗 Embedding）
python -m LinxiAgent                                        # CLI
# python -m LinxiAgent.app.web                              # Web → http://127.0.0.1:7860
```

**索引只建一次：** 成功后落在本地 `storage/`（不进 Git）。之后启动会直接加载；换 Embedding、改资料并 `rebuild`、或删索引后才会再消耗向量额度。

密钥只放 `.config`，勿提交仓库。

---

## 项目结构

```
LinxiAgent/
├── agent/          # Agent 主循环、会话历史、多模态消息（media）
├── rag/            # PDF 提取、切块、Embedding、FAISS / BM25 / RRF / Rerank
├── tools/          # search_knowledge / google_search
├── core/           # 配置、LLM 客户端、日志、trace
├── app/            # CLI / Web 入口
├── web/            # 前端静态页
├── eval/           # 检索评测
├── tests/
├── docs/           # README 演示截图
├── data/           # 知识库原文（不入库，自备）
├── storage/        # 索引 / 提取缓存（不入库，rebuild 生成）
├── sessions/       # 会话历史（不入库，自动生成）
├── .config.example
└── requirements.txt
```

### `data/` · `storage/` · `sessions/`

三者默认都在 `.gitignore`，**都不进仓库**。

| 目录 | 是否进仓库 | 说明 |
|------|------------|------|
| `data/` | 否 | 自备 pdf/md/txt；不建则本地检索无内容 |
| `storage/` | 否 | `pdf_extract` / `rebuild` 后自动生成；可删后重建 |
| `sessions/` | 否 | 首次对话自动生成 |

---

## 效果演示

### 建库 / Embedding

PDF 缓存命中后切块向量化（进度与预计剩余时间）：

![建库 Embedding 进度](docs/cli01.png)

### CLI 对话

索引落盘后启动 Agent，多会话命令 + ReAct 回答：

![CLI 对话](docs/cli02.png)

### Web 界面

`python -m LinxiAgent.app.web` → [http://127.0.0.1:7860](http://127.0.0.1:7860)

![Web 知识库问答](docs/web.png)

CLI 常用命令：

| 命令 | 作用 |
|------|------|
| `list` | 列出所有会话（`*` 为当前） |
| `new [标题]` | 新建会话 |
| `switch <序号>` | 切换到指定会话（如 `switch 1`） |
| `clear` | 清空**当前**会话内容，会话本身还在 |
| `rebuild` | 强制重建知识库索引（会再次 Embedding） |
| `/img <路径> [问题]` | 传图提问（也可用正文里 `@图片路径`） |
| `quit` | 退出 |

另有：`rename <标题>`、`delete <序号>`、`help`。Web 输入框旁点「图片」上传即可。

---

## Trace（可观测）

`.config` 中 `TRACE_ENABLED` 为 `true`（默认）时，每次对话自动追加一行到：

`storage/traces.jsonl`

记录：时间、会话 id、用户问题、各轮 LLM 耗时与 token、工具名与耗时、总耗时等。无需额外命令；用编辑器打开，或：

```bash
# 看最近几条（PowerShell）
Get-Content LinxiAgent\storage\traces.jsonl -Tail 3 -Encoding utf8
```

设 `"TRACE_ENABLED": "false"` 可关闭。当前无可视化看板，只是 JSONL 日志。

---

## 技术难点与解决

**1. 大体积 PDF 不能全量 OCR**  
2.7G 级资料全 OCR 极慢且贵。做法：按页流式读取；文本层字符数低于阈值才 OCR；提取结果缓存到 `storage/extracted/`，之后 `rebuild` 只读文本，避免重复解析。

**2. 噪声进库会污染检索**  
页眉页脚、水印、页码、合集重复推广页。做法：单文件用位置 + 跨页频率统计剔除；合集再用头尾跨文件频率抓模板噪声；领域词不写死在代码里，仅预留可选正则兜底。

**3. 纯向量对专有名词不稳**  
八股里大量缩写与术语。做法：FAISS 与 BM25 双路召回，RRF 融合，可选 Rerank；开关可关回纯向量，方便评测对比。

**4. 长会话撑爆上下文**  
历史全量落盘，发给模型时按轮数截断，且切口落在 user 消息上，避免截断半截 `tool_calls` 导致 API 报错。

**5. Agent 与 RAG 边界清晰**  
Agent 只负责工具循环与会话；检索、PDF、索引全在 `rag/`。换模型只改配置，不绑死某一家产品名。

**6. 多模态对话与文本模型分离**  
含图时切到 `VISION_MODEL`，纯文本仍用 `CHAT_MODEL`，避免全程走贵视觉模型；CLI `/img` 与 Web 上传统一成 OpenAI 兼容的 `image_url` 消息。

---

## 配置要点

复制 `.config.example` → `.config`。常用项：

| 字段 | 作用 |
|------|------|
| `DASHSCOPE_API_KEY` | 模型服务 Key（必填） |
| `SERPER_API_KEY` | 联网搜索（可选；不配则 `google_search` 不可用） |
| `BASE_URL` | OpenAI 兼容接口地址 |
| `CHAT_MODEL` / `VISION_MODEL` / `EMBEDDING_MODEL` / `RERANK_MODEL` | 对话 / 视觉 / 向量 / 精排（含图时用 `VISION_MODEL`） |
| `RAG_TOP_K` / `RAG_SCORE_MIN` | 检索条数与分数阈值 |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` / `RAG_BATCH_SIZE` | 切块与 Embedding 批大小 |
| `MAX_HISTORY_ROUNDS` | 发给模型的最近轮数（`<=0` 不截断） |
| `RAG_USE_BM25` / `RAG_USE_RERANK` | 混合检索 / 精排开关 |
| `REWRITE_QUERY` | 多轮查询改写 |
| `TRACE_ENABLED` | 是否写入 `storage/traces.jsonl` |
| `PDF_OCR_ENABLED` / `PDF_OCR_MIN_CHARS` | PDF OCR 开关与低文本阈值 |
| `PDF_NOISE_PATTERNS` | 额外噪声正则列表（默认 `[]`） |

换 Embedding 后必须 `rebuild`。改 PDF 规则后删除 `storage/extracted/` 再提取。

---

## 评测

```bash
cd ..
python -m LinxiAgent.eval.run_eval --baseline
python -m LinxiAgent.eval.run_eval
python -m pytest LinxiAgent/tests -q
```

---

## TODO

- [ ] 图文检索（多模态 RAG：以图搜库）
- [ ] 增量更新索引（避免全量 rebuild）
- [ ] 更细的 trace 看板与评测集样例

---

## License

MIT
