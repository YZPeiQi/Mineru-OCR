import subprocess
from pathlib import Path


def run_mineru_ocr_english(pdf_path: str, out_dir: str, backend: str = "pipeline"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 扫描版：强制 OCR
    # 英文：尝试传 -l en（不同版本可能不支持；不支持会报错）
    cmd = [
        "mineru",
        "-p", str(pdf_path),
        "-o", str(out),
        "-b", backend,
        "-m", "ocr",
        "-l", "en",
    ]
    subprocess.run(cmd, check=True)


def run_mineru_ocr_no_lang(pdf_path: str, out_dir: str, backend: str = "pipeline"):
    """如果你的 MinerU 不支持 -l 参数，用这个降级调用。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cmd = [
        "mineru",
        "-p", str(pdf_path),
        "-o", str(out),
        "-b", backend,
        "-m", "ocr",
    ]
    subprocess.run(cmd, check=True)


def collect_markdowns(out_dir: str) -> list[Path]:
    """收集全部 md，并按路径排序，保证合并顺序稳定。"""
    out = Path(out_dir)
    return sorted(out.rglob("*.md"), key=lambda p: p.as_posix().lower())


def merge_markdowns(md_files: list[Path], merged_md_path: str):
    merged = Path(merged_md_path)
    merged.parent.mkdir(parents=True, exist_ok=True)

    parts: list[str] = []
    for p in md_files:
        content = p.read_text(encoding="utf-8", errors="ignore").strip()
        if not content:
            continue
        parts.append(f"\n\n<!-- source: {p.as_posix()} -->\n\n")
        # 修正图片路径：md 文件所在目录的 images/ 改为绝对路径
        md_dir = p.parent
        images_dir = md_dir / "images"
        if images_dir.exists():
            # 把相对路径 images/xxx 替换成绝对路径
            abs_images = images_dir.resolve().as_posix()
            content = content.replace("](images/", f"]({abs_images}/")
        parts.append(content)

    merged.write_text(("".join(parts).lstrip() + "\n"), encoding="utf-8")


if __name__ == "__main__":
    pdf_path = "12345.pdf"
    mineru_out = "mineru_out"
    merged_md = "output/all.md"

    # 先尝试带语言参数（英文）
    try:
        run_mineru_ocr_english(pdf_path, mineru_out, backend="pipeline")
    except subprocess.CalledProcessError:
        # 如果失败，可能是你本机版本不支持 -l，自动降级不带语言参数再跑一次
        run_mineru_ocr_no_lang(pdf_path, mineru_out, backend="pipeline")

    md_files = collect_markdowns(mineru_out)
    if not md_files:
        raise RuntimeError(f"No .md files found under: {mineru_out}")

    merge_markdowns(md_files, merged_md)
    print("Done:", merged_md)