# -*- coding: utf-8 -*-
# Script: Chuyen doi rp9_sota_v4_supervised_pipeline.py -> .ipynb
# Su dung state-machine de xu ly dung triple-quote strings

import re
import json
import uuid
from pathlib import Path

SRC = Path("d:/NCKH/rp9_sota_v4_v3_supervised_pipeline.py")
DST = Path("d:/NCKH/rp9_sota_v4_v3_supervised_pipeline.ipynb")

src_text = SRC.read_text(encoding="utf-8")
lines = src_text.splitlines()

def new_id():
    return uuid.uuid4().hex[:8]

SECTION_BREAK = re.compile(r'^# =={10,}')

# -------------------------------------------------------------------
# Pass 1: State-machine scan tung dong
# State: "normal" | "in_code_multiline_q2" | "in_code_multiline_q3"
#        "in_md_q2" | "in_md_q3"
# -------------------------------------------------------------------
# Moi "token" la mot trong:
#   ("md",   text)    -> noi dung markdown (doc-string doc lap)
#   ("code", text)    -> dong code
#   ("break", text)   -> dau phan cach section (# ====)

tokens = []
state = "normal"
md_buf = []

i = 0
while i < len(lines):
    ln = lines[i]
    stripped = ln.strip()

    # ── Dang trong multi-line code string (f""" / assignment """...) ──
    if state in ("in_code_mq2", "in_code_mq3"):
        q = '"""' if state == "in_code_mq2" else "'''"
        tokens.append(("code", ln))
        if q in stripped and not stripped.startswith(q):
            # Dong co closing quote (nhung khong phai dong chi co """)
            state = "normal"
        elif stripped == q or stripped.startswith(q + " ") or stripped.endswith(q):
            # Dong la closing """
            state = "normal"
        i += 1
        continue

    # ── Dang trong multi-line markdown doc-string ──
    if state in ("in_md_q2", "in_md_q3"):
        q = '"""' if state == "in_md_q2" else "'''"
        if q in ln:
            # Dong ket thuc markdown
            before_close = ln[:ln.find(q)].rstrip()
            if before_close:
                md_buf.append(before_close)
            tokens.append(("md", "\n".join(md_buf).strip()))
            md_buf = []
            state = "normal"
        else:
            md_buf.append(ln)
        i += 1
        continue

    # ── Normal state ──

    # 1. Kiem tra section break
    if SECTION_BREAK.match(ln):
        tokens.append(("break", ln))
        i += 1
        continue

    # 2. Kiem tra triple-quote (chi xu ly khi o dau dong, khong co indent)
    if not ln[0:1].isspace():
        # Kiem tra xem dong co bat dau bang assignment co f""" / r""" khong
        # Pattern: <identifier> = f""" hoac <identifier> = """
        assign_match = re.match(r'^[A-Za-z_]\w*\s*=\s*([fFrRbBuU]*)("""|\'\'\')(.*)', ln)
        plain_md_match = re.match(r'^("""|\'\'\')(.*)', ln)

        if assign_match:
            # Day la assignment multi-line string -> code, KHONG phai markdown
            q_str = assign_match.group(2)
            after_open = assign_match.group(3)
            state = "in_code_mq2" if q_str == '"""' else "in_code_mq3"
            q = q_str
            tokens.append(("code", ln))
            # Kiem tra xem co dong ngay tren cung dong khong
            if q in after_open:
                state = "normal"
            i += 1
            continue

        elif plain_md_match:
            q_str = plain_md_match.group(1)
            after_open = plain_md_match.group(2)
            q = q_str
            # Kiem tra single-line markdown: """..."""
            if after_open.endswith(q) and len(after_open) > 0:
                inner = after_open[:-len(q)].strip()
                if inner:
                    tokens.append(("md", inner))
                i += 1
                continue
            else:
                # Multi-line markdown
                state = "in_md_q2" if q == '"""' else "in_md_q3"
                first_line = after_open.strip()
                md_buf = [first_line] if first_line else []
                i += 1
                continue

    # 3. Code binh thuong
    tokens.append(("code", ln))
    i += 1

# -------------------------------------------------------------------
# Pass 2: Gom tokens thanh cells
# -------------------------------------------------------------------
cells_raw = []
current_code = []

def flush_code(buf, out):
    content = "\n".join(buf).strip()
    if content:
        out.append(("code", content))
    return []

for tok_type, tok_text in tokens:
    if tok_type == "md":
        current_code = flush_code(current_code, cells_raw)
        cells_raw.append(("md", tok_text))
    elif tok_type == "break":
        current_code = flush_code(current_code, cells_raw)
        current_code = [tok_text]
    else:  # code
        current_code.append(tok_text)

flush_code(current_code, cells_raw)

# -------------------------------------------------------------------
# Pass 3: Xay dung notebook JSON (nbformat 4.5)
# -------------------------------------------------------------------
def make_md_cell(text):
    src_lines = [ln + "\n" for ln in text.splitlines()]
    if src_lines:
        src_lines[-1] = src_lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "id": new_id(),
        "metadata": {},
        "source": src_lines
    }

def make_code_cell(text):
    src_lines = [ln + "\n" for ln in text.splitlines()]
    if src_lines:
        src_lines[-1] = src_lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "id": new_id(),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src_lines
    }

cells = []
for ctype, content in cells_raw:
    if not content.strip():
        continue
    if ctype == "md":
        cells.append(make_md_cell(content))
    else:
        cells.append(make_code_cell(content))

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        },
        "accelerator": "GPU",
        "colab": {
            "provenance": [],
            "gpuType": "T4"
        }
    },
    "cells": cells
}

DST.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")

n_md   = sum(1 for c in cells_raw if c[0] == "md")
n_code = sum(1 for c in cells_raw if c[0] == "code")
print("OK Chuyen doi thanh cong!")
print(f"   Nguon : {SRC}")
print(f"   Dich  : {DST}")
print(f"   So cells: {len(cells)} ({n_md} markdown + {n_code} code)")
