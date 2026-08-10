# MinerU 文档解析工具说明

## 概述

MinerU 是上海人工智能实验室 OpenDataLab 团队开发的一站式开源高质量数据提取工具，支持 PDF、网页、电子书等多种格式转换为结构化的 Markdown/JSON 文件。该项目在 GitHub 上获得超过 17,400 颗星，被认为是目前开源领域最好用的 PDF 内容识别模型之一。

## 工作原理

### 1. 整体架构

MinerU 采用**双引擎架构**，结合了视觉语言模型（VLM）和 OCR 技术：

```
PDF/DOCX/图片
     │
     ▼
┌─────────────────────────────┐
│      MagicDoc 模型           │
│   (基于 InternVL 架构)        │
│      1.2B 参数               │
└─────────────────────────────┘
     │
     ▼
┌─────────────────────────────┐
│      多个专业模型协同          │
│  • LayoutLMv3 (布局分析)      │
│  • DocLayout-YOLO (文档布局)  │
│  • PaddleOCR (文字识别)       │
│  • TableMaster (表格解析)     │
└─────────────────────────────┘
     │
     ▼
Markdown / JSON
```

### 2. 核心处理流程

#### 2.1 文档布局分析
- 识别页面结构：单栏/多栏布局
- 检测页眉、页脚、脚注
- 定位标题、段落、列表
- 识别图片、表格、公式区域

#### 2.2 内容识别
- **文字识别**：基于 PaddleOCR，支持 109 种语言
- **表格处理**：跨页表格智能合并，转为 HTML 格式
- **公式转换**：数学公式转为 LaTeX 格式
- **图片提取**：保留原始图像并与文本关联

#### 2.3 结构保持
- 维持原始文档的层次结构
- 保留标题层级、列表缩进
- 保持段落顺序和阅读顺序
- 关联注释和引用关系

### 3. 支持的输入格式

| 格式 | 支持情况 |
|------|----------|
| PDF | 完整支持 |
| DOCX | 完整支持 |
| PPTX | 完整支持 |
| XLSX | 完整支持 |
| 图片 (JPG/PNG) | 完整支持 |
| 网页 | 完整支持 |
| 电子书 (EPUB) | 完整支持 |

### 4. 输出格式

- **Markdown**：保留结构化布局的文本
- **JSON**：包含完整元数据的结构化数据
  - 页面信息
  - 段落坐标
  - 图片位置
  - 表格结构
  - 公式内容

## 效果评估

### 1. 精度表现

| 指标 | 表现 |
|------|------|
| 文字识别准确率 | 极高，复杂场景精度媲美人类专家 |
| 布局保持度 | 优秀，多栏文档处理效果好 |
| 表格识别 | 优秀，跨页表格合并准确 |
| 公式识别 | 优秀，LaTeX 转换正确率高 |
| 目录结构 | 准确保留标题层级关系 |

### 2. 优势

1. **开源免费**：MIT 许可证，完全免费使用
2. **易于部署**：支持 Docker 快速部署，CPU/GPU 均可运行
3. **多语言支持**：支持 109 种语言识别
4. **结构保持**：最大限度保留原始文档结构
5. **表格强大**：跨页表格智能合并是亮点功能
6. **生态完善**：
   - 与 LangChain、LlamaIndex 等 RAG 框架集成
   - 提供 MCP Server 支持 Cursor、Claude Desktop 等 AI 工具
   - 有在线版本 mineru.net 可直接使用

### 3. 应用场景

- **RAG 数据处理**：为检索增强生成准备高质量文档数据
- **LLM 训练数据**：从文档中提取结构化语料
- **学术论文解析**：保留公式、表格、参考文献结构
- **企业文档数字化**：批量处理合同、报告等文档

## 使用方式

### 命令行使用

```bash
# 安装
pip install magic-pdf

# 基本用法
mineru -p input.pdf -o output_dir -m ocr -l zh  # 中文
mineru -p input.pdf -o output_dir -m ocr -l en  # 英文

# 完整参数
mineru -p <pdf_path> -o <out_dir> -b pipeline -m ocr -l <lang>
```

### Docker 部署

```bash
docker run -it --rm \
  -v /path/to/docs:/data \
  opendatalab/paddleocr
```

### API 服务

也提供在线版本 [mineru.net](https://mineru.net)，可直接上传文件使用。

## 版本历史

- **0.8.0** (2024年9月)：Docker 部署支持，HuggingFace/ModelScope 演示
- **0.7.1** (2024年8月)：新增 Paddle TableMaster 表格解析
- **0.5.x** 系列：持续迭代优化

## 相关资源

- GitHub: https://github.com/opendatalab/MinerU
- 知乎介绍: https://zhuanlan.zhihu.com/p/9219382055
- 在线体验: https://mineru.net
