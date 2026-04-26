# Agent Framework 部署文档（Conda 到运行全流程）

本文档覆盖从 **Conda 环境创建** 到 **程序运行**、**论文数据准备** 的完整步骤。
默认你在 Linux/macOS 终端，Windows 用户把路径分隔符改为 `\` 即可。

## 1. 前置要求

必须安装：

1. Conda（Miniconda/Anaconda）
2. Git
3. Ollama（本地模型服务）

可选但推荐：

1. `curl`（用于健康检查）
2. `tree`（用于目录查看）

## 2. 获取代码

如果你已经在本仓库可跳过。

```bash
git clone <你的仓库地址> paper_agent_v1
cd paper_agent_v1
```

## 3. 创建 Conda 环境

建议 Python 版本：`3.11`（与当前代码兼容性更稳）。

```bash
conda create -n paper-agent python=3.11 -y
conda activate paper-agent
```

验证：

```bash
python --version
```

## 4. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

当前依赖（已写入 `requirements.txt`）：

- `requests>=2.31.0`
- `pylatexenc>=2.10`
- `tqdm>=4.66.0`
- `pypdf>=4.0.0`

## 5. 安装并启动 Ollama（手动配置项）

这部分是 **手动配置**，不是 Python 依赖。

1. 安装 Ollama：  
   参考官网 `https://ollama.com/`

2. 启动服务：

```bash
ollama serve
```

3. 在新终端拉取模型（按你的机器性能选择）：

```bash
ollama pull qwen2.5:7b
ollama pull qwen3.5-moe-128k:35b
```

4. 健康检查：

```bash
curl http://localhost:11434/api/tags
```

如果返回模型列表 JSON，说明服务正常。

## 6. 需要手动配置的参数（重点）

你至少要确认以下配置：

1. LLM API 地址（`base_url`）
2. 规划/对话/技能使用的模型名
3. 工作区目录（论文文件所在目录）

### 6.1 LLM 基础配置

文件：`agent_framework/examples/run_paper_agent.py`

位置：
- `LLMConfig(base_url=..., model=...)`

默认值：

- `base_url="http://localhost:11434/v1"`
- `model="qwen3.5-moe-128k:35b"`

如果 Ollama 不在本机，改成你的服务地址，例如：

```python
base_url="http://<server-ip>:11434/v1"
```

### 6.2 多模型路由配置

文件：`agent_framework/examples/run_paper_agent.py`

函数：`_build_model_selector()`

可改字段：

- `planner_model`：意图识别模型
- `chat_model`：无技能命中时的通用对话模型
- `default_skill_model`：技能默认模型
- `skill_model_map`：按技能单独指定模型

### 6.3 工作区路径

文件：`agent_framework/examples/run_paper_agent.py`

默认：

```python
workspace_manager = WorkspaceManager("paper_agent/papers")
```

如果你的论文数据不在这个目录，改成实际路径。

## 7. 论文数据准备

系统按 `paper_id` 组织数据。`paper_id` 就是文件名去掉后缀。

工作区默认目录（相对仓库根目录）：

```text
paper_agent/papers/
├── pdf/        # 原始 PDF，供 pdf_parse 使用
├── en/         # 英文 markdown
├── zh/         # 中文 markdown
├── summary/    # 摘要输出（运行后自动创建）
├── compare/    # 对比输出（运行后自动创建）
├── cache/
├── glossary/
└── tex/
```

### 7.1 只走 PDF -> 翻译/总结/对比

把 PDF 放到：

```text
paper_agent/papers/pdf/<paper_id>.pdf
```

例如：

```bash
cp /your/path/paperA.pdf paper_agent/papers/pdf/paperA.pdf
cp /your/path/paperB.pdf paper_agent/papers/pdf/paperB.pdf
```

### 7.2 只总结（不解析 PDF）

可直接准备已有文本：

- `paper_agent/papers/zh/<paper_id>.md` 或
- `paper_agent/papers/en/<paper_id>.md`

## 8. 启动程序

在仓库根目录执行：

```bash
python -m agent_framework.examples.run_paper_agent
```

你会看到交互提示，然后可输入自然语言命令。

示例输入：

1. `翻译 paperA`
2. `只总结 paperA`
3. `比较 paperA 和 paperB`
4. `帮我解释一下 attention 机制`

行为说明：

- 命中技能：自动构建并执行 pipeline
- 未命中技能：自动回退到通用对话模型回答

## 9. 输出结果位置

常见输出：

- 解析文本：`paper_agent/papers/en/<paper_id>.md`
- 翻译结果：`paper_agent/papers/zh/<paper_id>.md`
- 摘要结果：`paper_agent/papers/summary/<paper_id>_summary.md`
- 对比结果：`paper_agent/papers/compare/<id1>__<id2>_compare.md`

程序终端会同时打印每个 skill 的：

- 使用模型
- success/failed 列表
- 输出路径

## 10. 常见问题排查

### 10.1 无法连接 Ollama

现象：启动后提示连接失败或请求超时。

检查顺序：

1. `ollama serve` 是否正在运行
2. `curl http://localhost:11434/api/tags` 是否有响应
3. `base_url` 是否与实际地址一致

### 10.2 模型不存在

现象：调用报 404 或 model not found。

处理：

```bash
ollama pull <模型名>
```

并确保 `run_paper_agent.py` 里的模型名和本地已拉取模型一致。

### 10.3 输入了技能请求但没执行

可能原因：

1. 没识别到论文 ID（文件名不匹配）
2. `compare` 但只给了 1 篇论文
3. 相关输入文件不存在（例如翻译时没有 PDF/en）

建议先用明确指令测试：

```text
翻译 paperA
总结 paperA
比较 paperA 和 paperB
```

## 11. 一次性快速命令（可复制执行）

```bash
conda create -n paper-agent python=3.11 -y
conda activate paper-agent
pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull qwen3.5-moe-128k:35b
python -m agent_framework.examples.run_paper_agent
```

