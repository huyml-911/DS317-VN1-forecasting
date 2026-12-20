const pptxgen = require('pptxgenjs');
const { autoFontSize } = require('./pptxgenjs_helpers/text');
const {
  warnIfSlideHasOverlaps,
  warnIfSlideElementsOutOfBounds,
} = require('./pptxgenjs_helpers/layout');

const pptx = new pptxgen();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'DS317-VN1';
pptx.subject = 'Kiểm soát dữ liệu đầu vào cho dự báo VN1';
pptx.title = 'Dữ liệu giá bất thường: xử lý thế nào cho dự báo?';
pptx.lang = 'vi-VN';
pptx.theme = {
  headFontFace: 'Aptos Display',
  bodyFontFace: 'Aptos',
  lang: 'vi-VN',
};

const C = {
  bg: 'F8F6F1', navy: '142B3B', teal: '057D78', tealPale: 'E7F3F0',
  card: 'FFFFFF', ink: '253848', muted: '596B76', border: 'DAE4E2',
  amber: 'A36022', amberPale: 'FFF2E4',
};
const sh = pptx.ShapeType;
const slide = pptx.addSlide();
slide.background = { color: C.bg };

function txt(text, x, y, w, h, size, color = C.ink, bold = false, extra = {}) {
  slide.addText(text, {
    x, y, w, h,
    fontFace: 'Aptos', fontSize: size, color, bold,
    margin: 0, valign: 'mid',
    ...autoFontSize(text, 'Aptos', { x, y, w, h, fontSize: size, minFontSize: size - 0.7, maxFontSize: size }),
    ...extra,
  });
}

function card(x, width, label, title, labelColor = C.teal) {
  const y = 2.28, height = 4.12;
  slide.addShape(sh.roundRect, {
    x, y, w: width, h: height, rectRadius: 0.12,
    fill: { color: C.card }, line: { color: C.border, width: 1 },
  });
  txt(label, x + 0.24, y + 0.25, width - 0.48, 0.25, 11.2, labelColor, true, { charSpacing: 0.7 });
  txt(title, x + 0.24, y + 0.65, width - 0.48, 0.88, 20.5, C.navy, true, { valign: 'top' });
  slide.addShape(sh.line, { x: x + 0.24, y: y + 1.64, w: width - 0.48, h: 0,
    line: { color: C.border, width: 0.8 } });
  return { x, y, width, height, bodyY: y + 1.87 };
}

txt('CHUẨN BỊ DỮ LIỆU  ·  KIỂM SOÁT DỮ LIỆU ĐẦU VÀO', 0.58, 0.38, 10.6, 0.27, 11.5, C.teal, true, { charSpacing: 1.2 });
txt('Dữ liệu giá bất thường: xử lý thế nào cho dự báo?', 0.58, 0.78, 12.0, 0.61, 27.5, C.navy, true);
txt('Cần kiểm tra xem cách xử lý có giúp dự báo VN1 tốt hơn và có dùng được lúc dự báo hay không.',
  0.58, 1.51, 12.0, 0.35, 14.7, C.muted);

const a = card(0.58, 3.94, 'VẤN ĐỀ', 'Giá trống hoặc lặp có thể làm sai đầu vào');
txt('Thấy dữ liệu bất thường chưa cho biết nên giữ, sửa hay bỏ.',
  a.x + 0.24, a.bodyY, a.width - 0.48, 0.88, 16, C.ink, false, { valign: 'top' });
slide.addShape(sh.roundRect, { x: a.x + 0.24, y: 5.32, w: a.width - 0.48, h: 0.72,
  rectRadius: 0.07, fill: { color: C.tealPale }, line: { color: C.tealPale, transparency: 100 } });
txt('Phát hiện vấn đề ≠ chứng minh cách sửa.',
  a.x + 0.38, 5.46, a.width - 0.76, 0.42, 13.1, C.teal, true);

const b = card(4.70, 3.94, 'ĐÃ KIỂM TRA', 'Thử điền giá và đổi cách xử lý');
txt('Che 10% giá đã biết để thử các cách điền.',
  b.x + 0.24, b.bodyY, b.width - 0.48, 0.50, 14.5, C.ink, false, { valign: 'top' });
txt('4,35%', b.x + 0.24, 4.67, 1.24, 0.46, 24, C.navy, true);
txt('lỗi thấp nhất được nêu', b.x + 1.52, 4.72, 2.02, 0.32, 12.8, C.muted);
slide.addShape(sh.roundRect, { x: b.x + 0.24, y: 5.28, w: b.width - 0.48, h: 0.76,
  rectRadius: 0.07, fill: { color: C.amberPale }, line: { color: C.amberPale, transparency: 100 } });
txt('Cách này cần giá tuần sau, nên không dùng được khi dự báo thời gian thực.',
  b.x + 0.38, 5.37, b.width - 0.76, 0.57, 12.6, C.amber, true, { valign: 'mid' });

const c = card(8.82, 3.94, 'KẾT LUẬN CÓ THỂ RÚT RA', 'Chưa xác định được cách xử lý tốt nhất');
txt('Trong thử nghiệm được nêu, bỏ đoạn giá phẳng làm điểm VN1 kém 5,84 điểm.',
  c.x + 0.24, c.bodyY, c.width - 0.48, 0.83, 14.6, C.ink, false, { valign: 'top' });
slide.addShape(sh.line, { x: c.x + 0.24, y: 5.12, w: c.width - 0.48, h: 0,
  line: { color: C.border, width: 0.8 } });
txt('Các thử nghiệm trên slide chưa cho thấy những cách sửa đã nêu giúp dự báo tốt hơn. Chưa có so sánh trực tiếp để kết luận đánh dấu tốt hơn sửa hoặc bỏ.',
  c.x + 0.24, 5.27, c.width - 0.48, 0.87, 13.4, C.teal, true, { valign: 'top' });

slide.addShape(sh.roundRect, { x: 0.58, y: 6.65, w: 11.98, h: 0.48,
  rectRadius: 0.07, fill: { color: 'E6EEF0' }, line: { color: 'E6EEF0', transparency: 100 } });
txt('Muốn chọn cách tốt nhất: so sánh trực tiếp giữ nguyên, đánh dấu, sửa và bỏ trên cùng phép chấm VN1.',
  0.80, 6.75, 11.52, 0.27, 14, C.navy, true);

warnIfSlideHasOverlaps(slide, pptx);
warnIfSlideElementsOutOfBounds(slide, pptx);
pptx.writeFile({ fileName: require('path').join(__dirname, 'overview_revised.pptx') });

