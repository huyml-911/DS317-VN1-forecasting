"""Tiện ích dựng file Word theo đúng mẫu các bài BT1–BT6 (dùng BT5 làm khuôn: giữ kiểu chữ, kiểu bảng, gạch đầu dòng)."""
import copy
import glob
import os
import re

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

BT_DIR = os.path.join(os.path.expanduser("~"), "Downloads", "VN1 - BT2 Dữ liệu sạch về cấu trúc, nhưng ô giá trống làm lộ đáp án và một nhà b")
DATE_LINE = "Nov 24, 2026 · DS317.R11, Nhóm 8"


def vn(x, d=1):
    """Số kiểu Việt: dấu phẩy thập phân, dấu chấm hàng nghìn."""
    if x is None:
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x, d=1, sign=False):
    if x is None:
        return "–"
    s = vn(x * 100, d)
    return ("+" + s if sign and x > 0 else s) + "%"


class Doc:
    def __init__(self):
        tpl = [f for f in glob.glob(os.path.join(BT_DIR, "*.docx")) if "BT5" in os.path.basename(f)][0]
        self.d = docx.Document(tpl)
        body = self.d.element.body
        for el in list(body):
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        self.width = self.d.sections[0].page_width - self.d.sections[0].left_margin - self.d.sections[0].right_margin

    def _runs(self, par, text):
        """**đậm** và *nghiêng* đơn giản."""
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not part:
                continue
            if part.startswith("**"):
                par.add_run(part[2:-2]).bold = True
            elif part.startswith("*"):
                par.add_run(part[1:-1]).italic = True
            else:
                par.add_run(part)
        return par

    def title(self, text):
        self.d.add_paragraph(text, style="Heading 1")
        self.d.add_paragraph(DATE_LINE)

    def h2(self, t):
        self.d.add_paragraph(t, style="Heading 2")

    def h3(self, t):
        self.d.add_paragraph(t, style="Heading 3")

    def p(self, t):
        return self._runs(self.d.add_paragraph(), t)

    def bullets(self, items):
        for it in items:
            par = self.d.add_paragraph(style="List Paragraph")
            pPr = par._p.get_or_add_pPr()
            numPr = OxmlElement("w:numPr")
            il = OxmlElement("w:ilvl"); il.set(qn("w:val"), "0")
            ni = OxmlElement("w:numId"); ni.set(qn("w:val"), "1")
            numPr.append(il); numPr.append(ni); pPr.append(numPr)
            self._runs(par, it)

    def table(self, header, rows, widths=None, font=9):
        n = len(header)
        t = self.d.add_table(rows=1 + len(rows), cols=n)
        t.style = self.d.styles["Table Grid"]
        tot = self.width
        if widths is None:
            widths = [1 / n] * n
        s = sum(widths)
        ws = [int(tot * w / s) for w in widths]
        tblPr = t._tbl.tblPr
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        for i, row in enumerate([header] + rows):
            tr = t.rows[i]
            if i == 0:
                trPr = tr._tr.get_or_add_trPr()
                hdr = OxmlElement("w:tblHeader"); trPr.append(hdr)
            for j, val in enumerate(row):
                c = tr.cells[j]
                c.width = ws[j]
                if i == 0:
                    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "F2F2F2")
                    c._tc.get_or_add_tcPr().append(shd)
                par = c.paragraphs[0]
                self._runs(par, str(val))
                for r in par.runs:
                    r.font.size = Pt(font)
                    if i == 0:
                        r.bold = True
        self.d.add_paragraph()
        return t

    def image(self, path, width_in=6.3, caption=None):
        par = self.d.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.add_run().add_picture(path, width=Inches(width_in))
        if caption:
            c = self.d.add_paragraph()
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = c.add_run(caption); r.italic = True; r.font.size = Pt(9)

    def code(self, text):
        for line in text.strip("\n").split("\n"):
            par = self.d.add_paragraph(style="Code")
            par.add_run(line)

    def save(self, name):
        path = os.path.join(BT_DIR, name)
        self.d.save(path)
        return path
