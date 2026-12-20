const pptxgen = require('pptxgenjs');
const { autoFontSize } = require('./pptxgenjs_helpers/text');
const {
  warnIfSlideHasOverlaps,
  warnIfSlideElementsOutOfBounds,
} = require('./pptxgenjs_helpers/layout');

const pptx = new pptxgen();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'DS317-VN1';
pptx.subject = 'Tóm tắt ba mức kiểm tra chất lượng dữ liệu TEMPO';
pptx.title = 'Chất lượng dữ liệu: khi nào nên sửa?';
pptx.lang = 'vi-VN';
pptx.theme = {
  headFontFace: 'Aptos Display',
  bodyFontFace: 'Aptos',
  lang: 'vi-VN',
};

const W = 13.333;
const H = 7.5;
const C = {
  bg: 'F8F6F1', navy: '142B3B', teal: '057D78', tealPale: 'E7F3F0',
  card: 'FFFFFF', ink: '253848', muted: '596B76', border: 'DAE4E2',
  line: 'BFD7D3', amber: 'A36022', amberPale: 'FFF2E4',
};
const sh = pptx.ShapeType;
const slide = pptx.addSlide();
slide.background = { color: C.bg };

function txt(text, x, y, w, h, size, color = C.ink, bold = false, extra = {}) {
  slide.addText(text, {
    x, y, w, h,
    fontFace: 'Aptos', fontSize: size, color, bold,
    margin: 0, breakLine: false, valign: 'mid',
    ...autoFontSize(text, 'Aptos', { x, y, w, h, fontSize: size, minFontSize: size - 0.5, maxFontSize: size }),
    ...extra,
  });
}
function rule(x, y, w) {
  slide.addShape(sh.line, { x, y, w, h: 0, line: { color: C.border, width: 0.8 } });
}
function card(x, label, question) {
  const y = 2.12, w = 3.93, h = 4.51;
  slide.addShape(sh.roundRect, {
    x, y, w, h, rectRadius: 0.12,
    fill: { color: C.card }, line: { color: C.border, width: 0.9 },
  });
  slide.addShape(sh.roundRect, {
    x: x + 0.24, y: y + 0.25, w: 0.85, h: 0.31, rectRadius: 0.07,
    fill: { color: C.tealPale }, line: { color: C.tealPale, transparency: 100 },
  });
  txt(label, x + 0.35, y + 0.28, 0.65, 0.23, 10.5, C.teal, true);
  txt(question, x + 0.24, y + 0.69, w - 0.48, 0.75, 21, C.navy, true, { valign: 'top', breakLine: false });
  rule(x + 0.24, y + 1.52, w - 0.48);
  return { x, y, w, h };
}

// Header: two lines preserve a spacious reading rhythm.
txt('CHẤT LƯỢNG DỮ LIỆU TEMPO', 0.58, 0.38, 7.7, 0.27, 11.5, C.teal, true, { charSpacing: 1.4 });
txt('Khi nào nên sửa dữ liệu?', 0.58, 0.75, 11.9, 0.64, 30, C.navy, true);
txt('Ba câu hỏi từ slide nguồn - giữ nguyên giá trị gốc khi chỉ mới phát hiện nghi vấn.',
  0.58, 1.48, 11.9, 0.34, 15.5, C.muted);

const a = card(0.58, 'MỨC 1', 'Dữ liệu có điểm đáng ngờ?');
txt('Kiểm tra 6 khía cạnh', a.x + 0.25, 3.80, 3.43, 0.31, 16.5, C.ink, true);
txt('Độ chính xác 0,9723.', a.x + 0.25, 4.19, 3.43, 0.29, 15.1);
txt('AUC từ 1,0 xuống 0,50 sau khi điền giá.', a.x + 0.25, 4.59, 3.43, 0.51, 14.4, C.ink, false, { valign: 'top' });
txt('2,54% doanh số nằm trong các đoạn giá lặp.', a.x + 0.25, 5.20, 3.43, 0.50, 14.4, C.ink, false, { valign: 'top' });
slide.addShape(sh.roundRect, { x: a.x + 0.24, y: 5.90, w: 3.45, h: 0.48,
  rectRadius: 0.07, fill: { color: C.tealPale }, line: { color: C.tealPale, transparency: 100 } });
txt('Gắn cờ để xem lại; vẫn giữ giá trị gốc.', a.x + 0.38, 5.98, 3.16, 0.30, 12.5, C.teal, true);

const b = card(4.70, 'MỨC 2', 'Nếu thiếu giá, cách điền nào dùng được?');
txt('Ẩn 10% giá đã biết để thử 6 cách điền.', b.x + 0.25, 3.80, 3.43, 0.53, 14.8, C.ink, false, { valign: 'top' });
txt('5,19%', b.x + 0.25, 4.47, 1.10, 0.42, 24, C.navy, true);
txt('lỗi của cách hiện tại', b.x + 1.38, 4.50, 2.25, 0.31, 13.8, C.muted);
rule(b.x + 0.25, 5.00, 3.43);
txt('4,35%', b.x + 0.25, 5.12, 1.10, 0.42, 24, C.teal, true);
txt('lỗi thấp nhất được liệt kê', b.x + 1.38, 5.14, 2.25, 0.34, 13.4, C.muted);
slide.addShape(sh.roundRect, { x: b.x + 0.24, y: 5.76, w: 3.45, h: 0.63,
  rectRadius: 0.07, fill: { color: C.amberPale }, line: { color: C.amberPale, transparency: 100 } });
txt('Cần giá tuần sau - chưa có khi dự báo.', b.x + 0.38, 5.85, 3.16, 0.43, 12.6, C.amber, true, { valign: 'mid' });

const c = card(8.82, 'MỨC 3', 'Sửa dữ liệu có làm dự báo tốt hơn?');
txt('Chỉ đổi 1 bước tiền xử lý; giữ nguyên mô hình.', c.x + 0.25, 3.80, 3.43, 0.52, 14.2, C.ink, false, { valign: 'top' });
txt('Bỏ đoạn giá phẳng', c.x + 0.25, 4.48, 2.55, 0.27, 13.8, C.ink, true);
txt('kém 5,84 điểm', c.x + 0.25, 4.79, 3.43, 0.29, 14.1, C.amber);
rule(c.x + 0.25, 5.17, 3.43);
txt('Sửa ngoại lệ', c.x + 0.25, 5.30, 1.26, 0.27, 13.2, C.ink, true);
txt('kém 0,28-0,45 điểm', c.x + 1.63, 5.30, 2.05, 0.27, 13.0, C.amber);
txt('Đổi cách điền giá', c.x + 0.25, 5.73, 1.58, 0.27, 12.7, C.ink, true);
txt('đổi ≤0,43 điểm', c.x + 1.99, 5.73, 1.69, 0.27, 12.7, C.muted);
txt('Đo bằng VN1 (điểm dự báo) và AccTEMPO (độ chính xác TEMPO).',
  c.x + 0.25, 6.10, 3.43, 0.40, 10.3, C.muted, false, { valign: 'top' });

// Footer aligns with the slide grid; these elements intentionally sit below the cards.
txt('Đánh dấu để xem lại. Chỉ sửa khi kiểm tra cho thấy dự báo tốt hơn.',
  0.58, 6.88, 9.80, 0.34, 16, C.navy, true);
txt('Theo số liệu trên slide nguồn', 10.56, 7.00, 2.18, 0.21, 10.2, C.muted, false,
  { align: 'right' });

warnIfSlideHasOverlaps(slide, pptx);
warnIfSlideElementsOutOfBounds(slide, pptx);
pptx.writeFile({ fileName: require('path').join(__dirname, 'overview.pptx') });
