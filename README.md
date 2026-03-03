# PDF OCR to TXT

将 PDF 扫描件逐页 OCR 识别为文字，输出为一个 UTF-8 的 txt 文件。支持中文、进度显示、实时写入与断点续跑。

## 功能

- **中英文 OCR**：基于 PaddleOCR，优先使用国内可快速下载的模型（百度云 BOS）
- **按页进度**：终端与进度文件中显示 `处理进度: 当前页/总页数 (百分比%)`
- **实时写入**：每页识别完立即追加写入 txt，可随时打开或 `tail -f` 查看
- **Checkpoint 断点续跑**：每页完成后保存进度；中断后再次运行同一 PDF 时从上次位置继续，无需重头开始
- **可选强制重跑**：使用 `--no-checkpoint` 可忽略 checkpoint 从头处理并覆盖已有输出

## 环境要求

- Python 3.8+
- 建议使用虚拟环境，避免与系统包冲突

## 安装

```bash
# 克隆仓库后进入目录
cd pdf-ocr-to-txt

# 创建虚拟环境（可选）
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 安装依赖（约需数分钟，含 PaddlePaddle）
pip install -r requirements-pdf-ocr.txt
```

首次运行时会从百度云 BOS 自动下载 PaddleOCR 模型（默认使用 mobile 模型，体积较小）。

## 使用

```bash
# 基本用法：输出与 PDF 同目录、同主名的 .txt
python pdf_ocr_to_txt.py 你的文件.pdf

# 指定输出路径
python pdf_ocr_to_txt.py 你的文件.pdf -o /path/to/输出.txt

# 提高清晰度（更慢）
python pdf_ocr_to_txt.py 你的文件.pdf --dpi 300

# 使用 server 模型（精度更高，模型约 182MB）
python pdf_ocr_to_txt.py 你的文件.pdf --server

# 忽略 checkpoint，从头处理并覆盖已有 txt
python pdf_ocr_to_txt.py 你的文件.pdf --no-checkpoint
```

## Checkpoint 说明

- 进度文件：与输出 txt 同目录下的 `.pdf_ocr_checkpoint_<输出主文件名>.json`
- 再次运行**同一 PDF、同一输出路径、同一 dpi** 时，会自动从上次完成的下一页继续，并追加写入 txt
- 全部完成后会自动删除该 checkpoint；若希望重新跑一遍，请使用 `--no-checkpoint`

## 许可证

MIT
