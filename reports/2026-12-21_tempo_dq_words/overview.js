const pptxgen = require('../2026-12-20_tempo_dq_redesign/node_modules/pptxgenjs');
const { autoFontSize } = require('./pptxgenjs_helpers/text');
const {
  warnIfSlideHasOverlaps,
  warnIfSlideElementsOutOfBounds,
} = require('./pptxgenjs_helpers/layout');
const path = require('path');

const pptx = new pptxgen();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'DS317-VN1';
pptx.subject = 'Đánh giá chất lượng dữ liệu ở ba mức';
pptx.title = 'Đánh giá chất lượng dữ liệu ở ba mức';
pptx.lang = 'vi-VN';
pptx.theme = {
  headFontFace: 'Aptos Display',
  bodyFontFace: 'Aptos',
  lang: 'vi-VN',
};

const C = {
  bg: 'F8F6F1',
  navy: '10233F',
  teal: '006B8B',
  card: 'FCFBF8',
  border: 'D2D8D4',
};
const sh = pptx.ShapeType;
const slide = pptx.addSlide();
slide.background = { color: C.bg };

function textBox(text, x, y, w, h, fontSize, color, bold = false, extra = {}) {
  slide.addText(text, {
    x, y, w, h,
    fontFace: 'Aptos',
    fontSize,
    color,
    bold,
    margin: 0,
    breakLine: false,
    valign: 'mid',
    ...autoFontSize(text, 'Aptos', {
      x, y, w, h,
      fontSize,
      minFontSize: Math.max(12, fontSize - 1.5),
      maxFontSize: fontSize,
    }),
    ...extra,
  });
}

textBox('CHẤT LƯỢNG DỮ LIỆU', 0.56, 0.76, 8.2, 0.28, 14, C.teal, true, { charSpacing: 1.0 });
textBox('Chất lượng dữ liệu được đánh giá ở 3 mức', 0.56, 1.18, 12.1, 0.58, 27.5, C.navy, true);
textBox('KIỂM TRA DỮ LIỆU, THỬ CÁCH ĐIỀN, ĐO LẠI TRÊN MÔ HÌNH',
  0.56, 1.98, 12.1, 0.3, 14, C.teal, true, { charSpacing: 0.65 });

const cards = [
  {
    x: 0.56,
    label: 'MỨC 1 · KIỂM TRA DỮ LIỆU',
    body: 'Rà soát giá trống, giá lặp và những đoạn giá bất thường trong dữ liệu.',
  },
  {
    x: 4.69,
    label: 'MỨC 2 · CHE VÀ ĐIỀN GIÁ',
    body: 'Che 10% giá đã biết, thử 6 cách điền và so sánh sai số trên phần giá bị che.',
    note: 'Nội suy có thể dùng giá tuần sau, nên không phù hợp với dự báo thực tế.',
  },
  {
    x: 8.82,
    label: 'MỨC 3 · ĐO TRÊN MÔ HÌNH',
    body: 'Giữ nguyên mô hình, chỉ đổi một bước xử lý dữ liệu.',
    detail: 'So sánh điểm dự báo để xem riêng thay đổi đó ảnh hưởng thế nào.',
  },
];

for (const [index, item] of cards.entries()) {
  const y = 2.98;
  const w = 3.82;
  const h = 2.64;
  // Text is intentionally contained by each card background shape.
  slide.addShape(sh.roundRect, {
    x: item.x, y, w, h,
    rectRadius: 0.11,
    fill: { color: C.card },
    line: { color: index === 2 ? C.teal : C.border, width: index === 2 ? 1.15 : 1 },
  });
  textBox(item.label, item.x + 0.24, y + 0.24, w - 0.48, 0.27, 14, C.teal, true, { charSpacing: 0.25 });

  if (item.note) {
    textBox(item.body, item.x + 0.24, y + 0.67, w - 0.48, 0.78, 16.5, C.navy, false, { valign: 'top' });
    textBox(item.note, item.x + 0.24, y + 1.68, w - 0.48, 0.68, 15, C.teal, true, { valign: 'top' });
  } else if (item.detail) {
    textBox(item.body, item.x + 0.24, y + 0.67, w - 0.48, 0.7, 16.5, C.navy, false, { valign: 'top' });
    textBox(item.detail, item.x + 0.24, y + 1.59, w - 0.48, 0.72, 15.5, C.teal, true, { valign: 'top' });
  } else {
    textBox(item.body, item.x + 0.24, y + 0.67, w - 0.48, 1.2, 16.5, C.navy, false, { valign: 'top' });
  }
}

slide.addNotes(`Hãy xem slide này như quy trình đi từ kiểm tra dữ liệu đến đo tác động lên dự báo.\n\nỞ mức 1, ta rà soát giá bị thiếu, giá lặp và những đoạn giá bất thường. Mục tiêu là nhận diện vấn đề trong dữ liệu đầu vào. Chỉ nhìn thấy bất thường thì chưa thể biết cách xử lý nào tốt hơn.\n\nSang mức 2, ta che 10% mức giá đã biết, thử sáu cách điền, rồi so sánh giá điền với phần đã che. Như vậy, ta kiểm tra sai khác trên dữ liệu có đáp án. Tuy nhiên, nội suy có thể cần giá tuần sau. Khi dự báo thật, giá tương lai chưa có, nên cách này không phù hợp.\n\nCuối cùng, ở mức 3, giữ nguyên mô hình và chỉ đổi một bước xử lý dữ liệu. Sau đó, so sánh điểm dự báo. Vì chỉ đổi một bước, kết quả cho biết thay đổi xử lý đó tác động thế nào trong mô hình đang dùng. Ba mức lần lượt giúp ta phát hiện vấn đề, kiểm tra cách điền và đo tác động lên dự báo.`);

warnIfSlideHasOverlaps(slide, pptx);
warnIfSlideElementsOutOfBounds(slide, pptx);
pptx.writeFile({ fileName: path.join(__dirname, 'overview.pptx') });
