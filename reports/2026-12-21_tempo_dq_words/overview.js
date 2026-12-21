const pptxgen = require('pptxgenjs');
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
    body: 'Kiểm tra giá còn trống, các đoạn dữ liệu lặp và sự khác biệt giữa hai giai đoạn.',
  },
  {
    x: 4.69,
    label: 'MỨC 2 · CHE VÀ ĐIỀN GIÁ',
    body: 'Che 10% giá đã biết, thử 6 cách điền rồi so sánh sai số doanh thu ở các ô bị che.',
    note: 'Nội suy cho sai số thấp nhất nhưng cần giá của tuần sau.',
  },
  {
    x: 8.82,
    label: 'MỨC 3 · ĐO TRÊN MÔ HÌNH',
    body: 'Cố định mô hình, thay đổi đúng một bước xử lý dữ liệu.',
    detail: 'So sánh điểm dự báo để đo tác động của riêng bước đó.',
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

slide.addNotes(`Ta kiểm tra chất lượng dữ liệu theo ba mức nối tiếp nhau. Mức đầu tiên nhìn vào dữ liệu, mức thứ hai thử cách điền trên phần đã biết đáp án, và mức cuối cùng xem việc xử lý dữ liệu có làm thay đổi điểm dự báo trong mô hình hay không.

Ở mức 1, ta kiểm tra giá còn trống, các đoạn dữ liệu lặp và sự khác biệt giữa hai giai đoạn. Đây là bước rà soát để chỉ ra những chỗ cần lưu ý. Nó chưa đánh giá cách điền nào hiệu quả, mà giúp xác định phần dữ liệu cần được kiểm tra kỹ hơn.

Sang mức 2, ta tạm che 10% giá vốn đã biết, sau đó thử sáu cách điền. Vì các giá trị ban đầu vẫn được giữ làm đáp án, ta có thể so sánh kết quả điền với giá thật ở chính những ô bị che. Chỉ số trong slide là sai số doanh thu, nên điều cần so sánh là mức chênh lệch doanh thu sau mỗi cách điền. Trong phép thử này, nội suy cho sai số thấp nhất. Nội suy là ước tính giá bị thiếu từ các mức giá ở hai phía. Trong phép thử này, cách tính ấy cần giá của tuần sau. Vì vậy, kết quả này cần được hiểu trong điều kiện đó, khi giá của tuần sau đã có.

Cuối cùng, ở mức 3, ta cố định mô hình và thay đổi đúng một bước xử lý dữ liệu. Sau đó, so sánh điểm dự báo. Khi mô hình không đổi và chỉ thay một bước, ta có thể nhìn vào ảnh hưởng riêng của bước xử lý đó trên mô hình đang dùng. Như vậy, ta đi từ rà soát dữ liệu, sang kiểm tra cách điền, rồi đến đo tác động trên dự báo. Đó là ba mức được nối thành một quy trình.`);

warnIfSlideHasOverlaps(slide, pptx);
warnIfSlideElementsOutOfBounds(slide, pptx);
pptx.writeFile({ fileName: path.join(__dirname, 'overview.pptx') });
