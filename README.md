# Paper Agent

交互式论文智能助手 (Interactive Academic Assistant)

## V0.1 功能

- 论文解析: 自动扫描 `papers/tex_src/` 中的 TeX 压缩包，解析为 Markdown
- 智能翻译: 基于哈希断点续传 + 滑动窗口的科研级翻译
- CLI 交互: 命令行交互界面

## 系统要求

- Python 3.8+
- Ollama (用于本地 LLM)

## 安装

1. 克隆项目
```bash
cd paper_agent
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

3. 安装 Ollama 并拉取模型
```bash
# 安装 Ollama (如果尚未安装)
# https://ollama.com/

# 拉取模型
ollama pull qwen2.5:32b
```

## 使用方法

1. 将 TeX 源码压缩包放入 `papers/tex_src/`

2. 运行 Paper Agent
```bash
cd paper_agent/paper_agent
python main.py
```

3. 按照 CLI 提示操作

## 目录结构

```
paper_agent/
├── main.py                   # 入口文件
├── cli_manager.py            # CLI 交互管理
├── workspace_manager.py      # 工作区管理
├── parser_engine.py          # TeX 解析引擎
├── llm_client.py             # LLM 客户端
├── skills/                   # 技能模块
│   ├── base_skill.py         # 基类
│   ├── translator.py         # 翻译技能 (已实现)
│   ├── summarizer.py         # 概括技能 (V0.2)
│   ├── comparer.py           # 对比技能 (V0.2)
│   └── chat_bot.py           # 问答技能 (V0.5)
└── papers/                   # 工作区
    ├── tex_src/              # TeX 源码
    ├── en_markdown/          # 英文 Markdown
    ├── zh_markdown/          # 中文 Markdown
    ├── json_cache/           # 缓存文件
    └── temp/                 # 临时目录
```

## 配置

修改 `llm_client.py` 中的 `LLMConfig` 可以更改:
- `base_url`: Ollama API 地址
- `model`: 使用的模型
- `timeout`: 超时时间
