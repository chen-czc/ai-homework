# Agent Framework 部署文档

从 Conda 环境创建到程序运行的完整步骤。

## 1. 前置要求

| 依赖 | 用途 |
|---|---|
| Conda（Miniconda/Anaconda） | Python 环境管理 |
| Git | 代码获取 |
| LLM API 服务 | 远程 API（智谱 GLM）或本地 Ollama，二选一 |

## 2. 获取代码

```bash
git clone <你的仓库地址> paper_agent_v1
cd paper_agent_v1
```

## 3. 创建 Conda 环境

```bash
conda create -n paper-agent python=3.11 -y
conda activate paper-agent
python --version
```

## 4. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

当前依赖：
- `requests>=2.31.0` — HTTP 通信
- `pylatexenc>=2.10` — LaTeX 解析
- `tqdm>=4.66.0` — 进度条
- `pypdf>=4.0.0` — PDF 文本提取

## 5. 配置 LLM 服务

### 5.1 方案 A：远程 API（推荐）

编辑项目根目录的 `config.json`：

```json
{
    "base_url": "https://open.bigmodel.cn/api/coding/paas/v4",
    "model": "glm-5",
    "api_key": "你的API Key",
    "timeout": 1200
}
```

当前支持的智谱模型（通过 `/models` 接口查询）：
- `glm-4.5`、`glm-4.5-air`
- `glm-4.6`、`glm-4.7`、`glm-4.7-flash`
- `glm-5`、`glm-5-turbo`、`glm-5.1`

### 5.2 方案 B：本地 Ollama

1. 安装 Ollama：参考 `https://ollama.com/`
2. 启动服务并拉取模型：

```bash
ollama serve
ollama pull qwen3:8b
```

3. 修改 `config.json`：

```json
{
    "base_url": "http://localhost:11434/v1",
    "model": "qwen3:8b",
    "api_key": null,
    "timeout": 600
}
```

### 5.3 验证连通性

```bash
python test_llm.py
```

正常输出：
```
连接测试: 通过
模型回复: ...
```

## 6. 多模型路由配置

文件：`agent_framework/examples/run_paper_agent.py` → `_build_model_selector()`

```python
def _build_model_selector():
    return ModelSelector(
        planner_model="glm-5.1",           # 意图识别模型
        chat_model="glm-5.1",              # 通用对话 + 记忆压缩模型
        default_skill_model="glm-5.1",     # 技能默认模型
        skill_model_map={
            "translate": "glm-4.7-flash",  # 翻译用轻量模型
            "summarize": "glm-5.1",        # 总结用强模型
            "compare": "glm-5.1",
            "pdf_parse": "glm-5.1",
        },
    )
```

说明：
- `planner_model` 负责意图识别，可以用轻量模型降低成本
- `translate` 调用频繁，建议用 flash 版本加速
- `summarize` / `compare` 需要高质量输出，建议用旗舰模型

## 7. 论文数据准备

### 7.1 工作区目录结构

程序启动时自动在 `papers/` 下创建子目录：

```
papers/
├── pdf/        ← 放入原始 PDF 文件
├── en/         ← 解析后的英文 Markdown（自动生成）
├── zh/         ← 翻译后的中文 Markdown（自动生成）
├── summary/    ← 结构化摘要（自动生成）
├── compare/    ← 对比报告（自动生成）
├── glossary/   ← 术语表缓存（自动生成）
└── tmp/        ← 临时文件（自动清理）
```

### 7.2 放入论文

将 PDF 文件放入 `papers/pdf/` 目录，文件名即为论文 ID：

```bash
cp /your/path/leWM.pdf papers/pdf/leWM.pdf
cp /your/path/attention.pdf papers/pdf/attention.pdf
```

### 7.3 跳过解析

如果已有英文或中文 Markdown，可直接放入对应目录，跳过 pdf_parse 步骤：

```bash
# 已有英文文本 → 跳过 pdf_parse，直接翻译/总结
cp /your/path/paperA.md papers/en/paperA.md

# 已有中文文本 → 跳过翻译，直接总结
cp /your/path/paperA_zh.md papers/zh/paperA.md
```

## 8. 启动程序

```bash
python run.py
```

或直接运行模块：

```bash
python -m agent_framework.examples.run_paper_agent
```

启动后看到交互提示：

```
===== Paper Agent (Interactive) =====
输入示例：
- 翻译 test
- 总结 leWM
- 比较 test 和 leWM
- 帮我解释一下 diffusion model 是什么（无技能时会走通用对话）
输入 `exit` 退出。

用户>
```

## 9. 交互示例

### 9.1 翻译论文

```
用户> 翻译 leWM
[Pipeline] pdf_parse -> translate
- skill=pdf_parse, model=glm-5.1, success=['leWM'], failed=[]
- skill=translate, model=glm-4.7-flash, success=['leWM'], failed=[]
[Output:parsed_paths] {'leWM': 'papers/en/leWM.md'}
[Output:zh_paths] {'leWM': 'papers/zh/leWM.md'}
```

### 9.2 带偏好的总结

```
用户> 总结 leWM，方法设计部分写详细一点
[Pipeline] summarize
- skill=summarize, model=glm-5.1, success=['leWM'], failed=[]
[Output:summary_paths] {'leWM': 'papers/summary/leWM_summary.md'}
```

### 9.3 利用记忆的指代

```
用户> 翻译 leWM         ← 第一轮
用户> 再帮我总结一下      ← 第二轮，Agent 通过记忆知道"再"指 leWM
```

### 9.4 通用对话

```
用户> diffusion model 是什么
[ChatFallback] Diffusion Model（扩散模型）是一种生成模型...
```

## 10. 输出文件位置

| 技能 | 输出路径 |
|---|---|
| pdf_parse | `papers/en/{paper_id}.md` |
| translate | `papers/zh/{paper_id}.md` |
| summarize | `papers/summary/{paper_id}_summary.md` |
| compare | `papers/compare/{id1}__{id2}_compare.md` |

## 11. 日志与记忆文件

所有日志和记忆文件位于 `llm_dialogue_logs/` 目录：

| 文件 | 说明 |
|---|---|
| `chat_YYYYMMDD.log` | 每日 LLM 请求/响应日志 |
| `memory_state.json` | 对话记忆快照（自动加载恢复） |
| `memory_operations.log` | 记忆操作审计（add/compress/load/clear） |

## 12. 常见问题

### 12.1 连接失败

```
警告：当前无法连接远程 LLM API。请检查 base_url 和 api_key 配置。
```

检查：
1. `config.json` 中 `base_url` 和 `api_key` 是否正确
2. 网络是否可访问 API 地址
3. 运行 `python test_llm.py` 验证连通性

### 12.2 意图识别不准

LLM 路由依赖 Planner 模型质量。如果频繁识别错误：
1. 检查 `planner_model` 是否为较强模型（建议 glm-5 以上）
2. 确保论文 PDF 已放入 `papers/pdf/` 且文件名与输入匹配

### 12.3 翻译输出不完整

可能原因：单批次内容过长，LLM 输出被 max_tokens 截断。
- 调大 `TRANSLATE_BATCH_COUNT`（`translate.py` 顶部宏定义）增加批次数
- 或在 `config.json` 中增大 `timeout` 值

### 12.4 程序运行异常

主循环已内置异常保护，LLM 超时或网络错误不会导致程序退出。终端会显示错误信息，可继续输入。

## 13. 快速启动命令

```bash
conda create -n paper-agent python=3.11 -y
conda activate paper-agent
pip install -r requirements.txt
# 编辑 config.json 填入 API Key
# 将 PDF 放入 papers/pdf/
python run.py
```
