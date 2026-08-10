# MinerU-OCR

基于 [MinerU](https://github.com/opendatalab/MinerU) 的 PDF 文档识别工具，将 PDF 转换为结构化的 Markdown 文件。

## 快速开始

### 安装依赖

```bash
pip install magic-pdf
```

确保 `mineru` 命令可用。

### 运行

```bash
python minerU_ocr.py
```

处理流程：
1. 读取 `12345.pdf`
2. 调用 MinerU 进行 OCR 识别
3. 合并输出的 Markdown 文件
4. 结果保存到 `output/all.md`

## 项目结构

```
minerU_ocr.py      # 主程序
12345.pdf          # 测试用 PDF 文件
mineru_out/        # MinerU 原始输出
output/all.md      # 合并后的最终结果
```

## MinerU 输出说明

`mineru_out/` 目录下每个 PDF 会生成：

| 文件 | 说明 |
|------|------|
| `{name}_model.json` | 文档模型输出 |
| `{name}_middle.json` | 中间处理数据 |
| `{name}_content_list.json` | 内容列表 |
| `{name}.md` | Markdown 格式 |
| `{name}_span.pdf` | 布局 PDF |
| `{name}_layout.pdf` | 布局分析 PDF |
| `{name}_origin.pdf` | 原始 PDF |
| `images/` | 提取的图片 |

## 配置

`minerU_ocr.py` 中的主要参数：

- `pdf_path` — 输入 PDF 路径
- `out_dir` — MinerU 输出目录
- `merged_md` — 合并后的 Markdown 路径
- `backend` — 后端模式，默认为 `pipeline`

如需处理其他 PDF，修改 `minerU_ocr.py` 中的文件路径即可。
