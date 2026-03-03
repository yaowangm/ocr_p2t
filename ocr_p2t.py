#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ocr_p2t：PDF 扫描件 OCR 转 TXT
将 PDF 每一页当作图片进行 OCR（支持中英文），合并为一个大 txt 文件，并显示处理进度。
"""

import argparse
import json
import os
import sys
from pathlib import Path

# 优先从百度云 BOS（北京）下载模型，国内访问快；跳过连通性检查避免卡住
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "bos")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
# 禁用 MKLDNN/oneDNN，避免 Paddle 3.3+ CPU 推理的 ConvertPirAttribute2RuntimeAttribute 报错
os.environ.setdefault("FLAGS_use_mkldnn", "0")

try:
    import fitz  # PyMuPDF
except ImportError:
    print("请先安装 PyMuPDF: pip install PyMuPDF", file=sys.stderr)
    sys.exit(1)

try:
    from paddleocr import PaddleOCR
    import numpy as np
except ImportError:
    print("请先安装 PaddleOCR 及依赖: pip install paddlepaddle paddleocr", file=sys.stderr)
    sys.exit(1)


def pdf_page_to_array(page, dpi=200):
    """将 PDF 一页渲染为 numpy 数组 (RGB)，用于 PaddleOCR。"""
    # 72 DPI 为 PDF 默认，放大倍数得到目标 DPI
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8)
    img = img.reshape((pix.height, pix.width, pix.n))
    if img.shape[2] == 4:
        img = img[:, :, :3]
    return img


def _checkpoint_path(txt_path: Path) -> Path:
    """ocr_p2t 进度 checkpoint 文件路径。"""
    return txt_path.parent / f".ocr_p2t_checkpoint_{txt_path.stem}.json"


def _load_checkpoint(txt_path: Path, pdf_path: Path, total: int, dpi: int) -> int:
    """若存在且匹配当前 PDF/页数/dpi，返回下一待处理页（0-based）；否则返回 0。"""
    cp_path = _checkpoint_path(txt_path)
    if not cp_path.is_file():
        return 0
    try:
        with open(cp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if (
            data.get("pdf_path") == str(pdf_path)
            and data.get("total_pages") == total
            and data.get("dpi") == dpi
        ):
            last = data.get("last_completed_page", -1)
            if 0 <= last < total:
                return last + 1
    except Exception:
        pass
    return 0


def _save_checkpoint(txt_path: Path, pdf_path: Path, total: int, dpi: int, last_completed_page: int) -> None:
    """保存 ocr_p2t 进度 checkpoint。"""
    cp_path = _checkpoint_path(txt_path)
    try:
        with open(cp_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "pdf_path": str(pdf_path),
                    "total_pages": total,
                    "dpi": dpi,
                    "last_completed_page": last_completed_page,
                },
                f,
                ensure_ascii=False,
            )
    except Exception:
        pass


def ocr_pdf_to_txt(
    pdf_path: str,
    txt_path: str = None,
    dpi: int = 200,
    use_gpu: bool = False,
    use_server_model: bool = False,
    no_checkpoint: bool = False,
):
    """
    ocr_p2t：对 PDF 逐页 OCR，输出一个 txt 文件。
    支持 checkpoint：每页完成后保存进度，中断后再次运行可从上次位置恢复。

    :param pdf_path: 输入的 PDF 文件路径
    :param txt_path: 输出的 txt 文件路径，默认与 PDF 同目录同主名
    :param dpi: 渲染分辨率，越高识别越准但越慢，默认 200
    :param use_gpu: 是否使用 GPU 加速
    :param use_server_model: 若 True 使用 server 模型（更大更准），默认 False 使用 mobile 模型（体积小、国内下载快）
    :param no_checkpoint: 若 True 忽略已有 checkpoint，从头开始
    """
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

    if txt_path is None:
        txt_path = pdf_path.with_suffix(".txt")
    else:
        txt_path = Path(txt_path).resolve()

    doc = fitz.open(pdf_path)
    total = len(doc)

    if total == 0:
        doc.close()
        raise ValueError("PDF 没有页面")

    txt_path.parent.mkdir(parents=True, exist_ok=True)
    start_page = 0 if no_checkpoint else _load_checkpoint(txt_path, pdf_path, total, dpi)
    if start_page > 0:
        char_count = len(txt_path.read_text(encoding="utf-8"))
        print(f"从 checkpoint 恢复，从第 {start_page + 1} 页继续（共 {total} 页）", flush=True)
    else:
        char_count = 0

    # 默认用 mobile 模型（约 21MB，国内从 BOS 下载快）；可选 server 模型（约 182MB，精度略高）
    if use_server_model:
        ocr = PaddleOCR(lang="ch")  # server_det + server_rec
    else:
        ocr = PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="PP-OCRv5_mobile_rec",
        )
    progress_file = txt_path.parent / ".ocr_p2t_progress.txt"

    def show_progress(current: int, total_pages: int) -> None:
        pct = 100.0 * current / total_pages
        msg = f"处理进度: {current}/{total_pages} 页 ({pct:.1f}%)"
        print(msg, flush=True)
        try:
            progress_file.write_text(msg, encoding="utf-8")
        except Exception:
            pass

    if start_page == 0:
        print(f"开始 OCR，共 {total} 页。结果将实时写入: {txt_path}", flush=True)
        print("说明：首页若为封面/图片，识别可能异常，从正文页起即为正常中文。", flush=True)
    file_mode = "a" if start_page > 0 else "w"
    with open(txt_path, file_mode, encoding="utf-8") as f:
        for i in range(start_page, total):
            show_progress(i + 1, total)

            page = doc[i]
            img = pdf_page_to_array(page, dpi=dpi)
            result = ocr.predict(img)

            # PaddleOCR 3.x 返回 OCRResult 对象，文本在 rec_texts 中（旧版为 [[box,(text,conf)],...]）
            page_texts = []
            if result and result[0]:
                res = result[0]
                if hasattr(res, "get") and "rec_texts" in res:
                    for txt in res["rec_texts"]:
                        if isinstance(txt, (list, tuple)):
                            txt = txt[0] if txt else ""
                        if isinstance(txt, str) and txt.strip():
                            page_texts.append(txt.strip())
                else:
                    # 兼容旧版列表格式
                    for line in (res if isinstance(res, list) else []):
                        if line and len(line) >= 2:
                            text = line[1][0] if isinstance(line[1], (list, tuple)) else line[1]
                            if isinstance(text, (list, tuple)):
                                text = text[0] if text else ""
                            if text:
                                page_texts.append(str(text).strip())

            page_content = "\n".join(page_texts)
            if i > 0 or start_page > 0:
                f.write("\n\n")
            f.write(page_content)
            char_count += len(page_content)
            f.flush()
            _save_checkpoint(txt_path, pdf_path, total, dpi, i)

    doc.close()

    try:
        progress_file.unlink(missing_ok=True)
        _checkpoint_path(txt_path).unlink(missing_ok=True)
    except Exception:
        pass
    print(f"已完成。共 {total} 页，约 {char_count} 字，已保存: {txt_path}", flush=True)
    return str(txt_path)


def main():
    parser = argparse.ArgumentParser(
        description="ocr_p2t：将 PDF 扫描件逐页 OCR 为文字，输出为一个 txt 文件（支持中文，显示进度，断点续跑）"
    )
    parser.add_argument("pdf", type=str, help="输入的 PDF 文件路径")
    parser.add_argument("-o", "--output", type=str, default=None, help="输出的 txt 文件路径（默认与 PDF 同目录同主名）")
    parser.add_argument("--dpi", type=int, default=200, help="渲染分辨率，默认 200（越高越清晰越慢）")
    parser.add_argument("--gpu", action="store_true", help="使用 GPU 加速（需已安装 GPU 版 PaddlePaddle）")
    parser.add_argument(
        "--server",
        action="store_true",
        help="使用 server 模型（约 182MB，精度更高；默认使用 mobile 约 21MB，国内下载快）",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="忽略已有 checkpoint，从头开始处理（会覆盖已有输出文件）",
    )
    args = parser.parse_args()

    try:
        ocr_pdf_to_txt(
            args.pdf,
            txt_path=args.output,
            dpi=args.dpi,
            use_gpu=args.gpu,
            use_server_model=args.server,
            no_checkpoint=args.no_checkpoint,
        )
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"处理出错: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
