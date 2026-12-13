"""Read Quyền's assignment rows from the VN1 workbook without changing it."""

from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "tasks" / "VN1 – Phân công chạy mô hình.xlsx"
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def text_of(node):
    return "".join(part.text or "" for part in node.iter(f"{{{MAIN}}}t"))


with ZipFile(WORKBOOK) as archive:
    shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    shared = [text_of(item) for item in shared_root.findall(f"{{{MAIN}}}si")]
    sheet = ET.fromstring(archive.read("xl/worksheets/sheet3.xml"))

    for row in sheet.iter(f"{{{MAIN}}}row"):
        cells = {}
        for cell in row.findall(f"{{{MAIN}}}c"):
            value = cell.find(f"{{{MAIN}}}v")
            if cell.get("t") == "inlineStr":
                item = text_of(cell)
            elif value is None:
                item = ""
            elif cell.get("t") == "s":
                item = shared[int(value.text)]
            else:
                item = value.text or ""
            column = "".join(char for char in cell.get("r", "") if char.isalpha())
            cells[column] = item
        if row.get("r") == "1" or cells.get("C") == "Quyền":
            fields = "ABCDEFG"
            print(
                f"Dòng {row.get('r')}: "
                + " | ".join(f"{key}={cells[key]}" for key in fields if cells.get(key))
            )
