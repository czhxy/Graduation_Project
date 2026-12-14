# -*- coding: utf-8 -*-
import os
import sys
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "docs", "任务书 Transformer大模型图像分类中的背景依赖分析与抑制研究.docx")

def iter_block_items(parent):
    from docx.oxml.ns import qn
    parent_elm = parent.element.body
    for child in parent_elm.iterchildren():
        if child.tag == qn('w:p'):
            yield Paragraph(child, parent)
        elif child.tag == qn('w:tbl'):
            yield Table(child, parent)


def main():
    doc = Document(path)
    out = []
    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            t = block.text.strip()
            if t:
                out.append(f"[{block.style.name}] {t}")
        else:
            out.append("[TABLE]")
            for row in block.rows:
                cells = [c.text.strip().replace("\n", " / ") for c in row.cells]
                out.append(" | ".join(cells))
            out.append("[/TABLE]")

    print("\n".join(out))


if __name__ == "__main__":
    main()
