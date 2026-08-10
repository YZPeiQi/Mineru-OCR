# MinerU-OCR

基于 [MinerU](https://github.com/opendatalab/MinerU) 构建的智能 PDF 文档识别与结构化提取工具。专注于将复杂 PDF 文档精准转换为高质量 Markdown 格式，保留原始文档的层级结构与视觉布局。

## 核心能力

- **端到端 PDF 解析** — 自动识别文档布局、提取文本内容与图像
- **结构化输出** — 生成 Markdown/JSON 格式，便于后续处理与检索
- **图像保留** — 内嵌图像智能归一化，确保文档可移植性
- **多语言支持** — 默认启用英文 OCR，可扩展至其他语言

## 快速开始

### 环境要求

```bash
pip install magic-pdf
```

确保 `mineru`（magic-pdf）命令行工具已正确安装并可访问。

### 使用方式

```bash
python minerU_ocr.py
```

**处理流程：**

```
输入 PDF → MinerU OCR 识别 → Markdown 合并 → 结构化输出
   ↓                                    ↓
12345.pdf                        output/all.md
```

## 项目架构

```
minerU_ocr.py          # 核心入口，编排整个处理管线
├── run_mineru_ocr_english()    # 英文 OCR 模式
├── run_mineru_ocr_no_lang()    # 无语言标识模式（兼容）
├── collect_markdowns()          # 结果收集
└── merge_markdowns()            # 跨文件合并与路径修正

12345.pdf              # 输入样本
mineru_out/            # MinerU 原始工件
output/all.md          # 最终合并结果
```

## 输出工件说明

每个输入 PDF 在 `mineru_out/` 下生成以下文件：

| 工件 | 说明 |
|------|------|
| `{name}_model.json` | 文档结构模型（树状层级） |
| `{name}_middle.json` | 管线中间数据 |
| `{name}_content_list.json` | 扁平化内容列表 |
| `{name}.md` | 分页 Markdown |
| `{name}_span.pdf` | Span 级别 PDF |
| `{name}_layout.pdf` | 布局分析可视化 |
| `{name}_origin.pdf` | 原始 PDF 副本 |
| `images/` | 提取的图像资源 |

## 配置参考

`minerU_ocr.py` 中的关键参数：

| 参数 | 类型 | 说明 |
|------|------|------|
| `pdf_path` | `str` | 输入 PDF 文件路径 |
| `out_dir` | `str` | MinerU 输出目录 |
| `merged_md` | `str` | 合并后 Markdown 路径 |
| `backend` | `str` | 执行后端（默认 `pipeline`） |

如需处理其他 PDF，修改对应变量值即可。

## 扩展自定义

```python
# 切换无语言标识模式（部分 MinerU 版本）
result = run_mineru_ocr_no_lang(pdf_path, out_dir, backend)

# 自定义输出路径
result = run_mineru_ocr_english("path/to/your.pdf", "your_output_dir", "pipeline")
```
