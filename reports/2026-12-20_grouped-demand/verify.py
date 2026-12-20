"""Verify the diagram without importing project code or opening forecast data.

Run from the project root with .venv/Scripts/python.exe and redirect to task.log.
Requires Playwright 1.66.1 (Python >=3.10) and installed Microsoft Edge.
"""

from pathlib import Path
import hashlib
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKILL = Path.home() / ".agents/skills/diagram-design"
HTML = HERE / "overview.html"
SVG = HERE / "overview.svg"


def digest(data):
    return hashlib.sha256(data).hexdigest()


print("Tác vụ: sơ đồ tổng quan trộn theo nhóm nhu cầu, 2026-12-20", flush=True)
print("Thực hiện trực tiếp theo yêu cầu; không ủy quyền, không chạy pipeline.", flush=True)
print("Python:", sys.version.split()[0], flush=True)
print("Thiết kế: kiến trúc 1280 × 720, màu và kiểu chữ suy ra từ ảnh slide người dùng gửi.", flush=True)
print("Phông hệ thống: Segoe UI, Arial; không cần mạng khi xem.", flush=True)
print("Phạm vi nguồn: chỉ đọc các tệp .py được liệt kê; không đọc cấu hình trọng số hoặc dữ liệu.", flush=True)
with zipfile.ZipFile(ROOT / "results/goi_demo_VN1.zip") as archive:
    for name in (
        "VN1/scripts/06_forecast.py",
        "VN1/scripts/07_forecast_v2.py",
        "VN1/scripts/14_luu_mo_hinh.py",
        "VN1/scripts/15_du_bao_demo.py",
    ):
        print("Nguồn SHA256:", name, digest(archive.read(name)), flush=True)

for script, args in (
    ("self_check.py", [str(HTML)]),
    ("export_svg.py", [str(HTML), str(SVG), "--system-fonts"]),
):
    result = subprocess.run(
        [sys.executable, str(SKILL / "scripts" / script), *args],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    print(script, result.stdout.strip(), flush=True)
    if result.stderr:
        print(result.stderr.strip(), flush=True)

root = ET.parse(SVG).getroot()
assert root.attrib["viewBox"] == "0 0 1280 720"
assert root.attrib["role"] == "img"
assert "http" not in " ".join(root.itertext())
assert "\u2014" not in HTML.read_text(encoding="utf-8")

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1408, "height": 1000}, device_scale_factor=1)
    requests, errors = [], []
    page.on("request", lambda request: requests.append(request.url))
    page.on("pageerror", lambda error: errors.append(str(error)))
    print("Trình duyệt:", browser.version, flush=True)
    page.goto(HTML.as_uri())
    page.evaluate("document.fonts.ready")
    geometry = page.locator("svg").evaluate("""svg => {
      const text = [...svg.querySelectorAll('text')].map(e => {
        const b = e.getBBox();
        return {text: e.textContent, x:b.x, y:b.y, w:b.width, h:b.height};
      });
      const outside = text.filter(b => b.x < 0 || b.y < 0 || b.x+b.w > 1280 || b.y+b.h > 720);
      const collisions = [];
      for(let i=0;i<text.length;i++) for(let j=i+1;j<text.length;j++) {
        const a=text[i], b=text[j];
        if(a.x < b.x+b.w && a.x+a.w > b.x && a.y < b.y+b.h && a.y+a.h > b.y)
          collisions.push([a.text,b.text]);
      }
      const panels = [...svg.querySelectorAll('rect')].filter(e => e.hasAttribute('rx'));
      const overflow = [];
      for(const e of panels) {
        const r=e.getBBox();
        for(const t of text) if(t.x>=r.x && t.x<r.x+r.width && t.y>=r.y && t.y<r.y+r.height)
          if(t.x+t.w > r.x+r.width-12 || t.y+t.h > r.y+r.height-8) overflow.push(t.text);
      }
      return {outside,collisions,overflow,font:getComputedStyle(svg.querySelector('text')).fontFamily};
    }""")
    assert not geometry["outside"], geometry
    assert not geometry["collisions"], geometry
    assert not geometry["overflow"], geometry
    print("Kiểm tra chữ: không tràn khung, không chồng lấn; phông:", geometry["font"], flush=True)
    source_labels = page.locator("svg text").all_text_contents()
    page.locator("svg").screenshot(path=str(HERE / "preview.png"))
    page.set_viewport_size({"width": 390, "height": 844})
    mobile = page.evaluate("""() => {
      const c=document.querySelector('.diagram-container');
      c.scrollLeft=c.scrollWidth;
      return {page:document.documentElement.scrollWidth,viewport:innerWidth,
        scroll:c.scrollLeft,svg:document.querySelector('svg').getBoundingClientRect().width};
    }""")
    assert mobile["page"] <= mobile["viewport"], mobile
    assert mobile["scroll"] > 0 and mobile["svg"] >= 1280, mobile
    print("Màn hình 390px: trang không tràn ngang, sơ đồ cuộn cục bộ được.", flush=True)
    page.emulate_media(media="print")
    assert page.locator("svg").evaluate("e=>getComputedStyle(e).minWidth") == "0px"
    print("Bản in: bỏ chiều rộng tối thiểu để hiển thị toàn sơ đồ.", flush=True)
    page.emulate_media(media="screen")
    page.set_viewport_size({"width": 1280, "height": 720})
    page.goto(SVG.as_uri())
    page.evaluate("document.fonts.ready")
    assert page.locator("parsererror").count() == 0
    assert page.locator("text").all_text_contents() == source_labels
    page.screenshot(path=str(HERE / "preview-svg.png"))
    assert not errors, errors
    assert not [r for r in requests if r.startswith(("http:", "https:"))], requests
    print(f"SVG độc lập: XML hợp lệ, giữ nguyên {len(source_labels)} nhãn; không lỗi trình duyệt, không yêu cầu mạng.", flush=True)
    browser.close()

for path in (HTML, SVG, HERE / "preview.png", HERE / "preview-svg.png"):
    print("Đầu ra SHA256:", path.name, digest(path.read_bytes()), flush=True)
print("Kiểm tra tự động: ĐẠT. Ảnh render được giữ lại để kiểm tra trực quan.", flush=True)
