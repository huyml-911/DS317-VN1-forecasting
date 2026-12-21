/* Dashboard VN1 (DS317, Nhóm 8). Một đối tượng trạng thái S; mỗi tab đọc một tệp JSON do chuan_bi_du_lieu.py ghi.
   Nguyên tắc trình bày: tổng quan trước, lọc/zoom sau, chi tiết khi cần (Shneiderman); tiêu đề là kết luận;
   xám là màu chính + một màu nhấn; đỏ/xanh chỉ cho trạng thái, luôn kèm ▲▼ và chữ; trục cột bắt đầu từ 0. */
"use strict";

const S = {
  tab: "tong-quan", nbh: "tat_ca", d: {}, csv: {}, da_ve: {},
  dx: { a: null, nguong: 0.15, hd: new Set(), kb: "", kho: "", tim: "", sap: ["thu_hang", 1], trang: 0, moi_trang: 25 },
  db: { xem: "tat_ca", tap: "test", naive: false },
  kp: { kb_theo: "dt" }, cl: { pb: "Sạch" },
};
const MAU = { nhan: "#1d5fd6", nhanNhat: "rgba(29,95,214,.16)", xam: "#9aa3ae", xamNhat: "#d5dae1", chu: "#1f2933", chuNhat: "#5f6b7a",
  tot: "#18794e", xau: "#b42318", canh: "#a15c07" };
const MAU_KB = ["#1d5fd6", "#0f8b8d", "#7a5af8", "#c2417a", "#d9730d", "#8a94a3", "#c4cad3"];
const MAU_TP = { gbm: "#1d5fd6", C2: "#0f8b8d", naive: "#9aa3ae", "tsb_a0.2": "#d9730d", mean13: "#c4cad3" };
const TEN_TP = { gbm: "GBM", C2: "Chronos-2", naive: "Naive", "tsb_a0.2": "TSB", mean13: "TB 13 tuần" };
const TEN_NHOM = { smooth: "Bán đều", erratic: "Bán thất thường", intermittent: "Lâu lâu mới bán", lumpy: "Thưa và thất thường", new: "Sản phẩm mới" };
const DO_TIN = ["Dự kiến khá chắc chắn.", "Lượng bán lên xuống mạnh: nên theo dõi giữa quý.",
  "Khó đoán tuần nào có đơn: nên giữ ít hàng, đặt bổ sung khi cần.", "Khó đoán nhất: nên rà soát thủ công trước khi đặt.",
  "Sản phẩm mới thường bán nhiều hơn dự kiến: nên đặt theo mức cao và rà soát thủ công.",
  "Đã lâu không bán: không nên nhập thêm nếu chưa có kế hoạch bán lại.", "Chưa có giá bán: cần bổ sung giá để dự kiến chính xác hơn."];
const HANH_DONG = ["Nhập mới", "Nhập thêm", "Giữ mức", "Giảm nhập"];
const MAU_HD = { "Nhập mới": "tot", "Nhập thêm": "tot", "Giữ mức": "xam", "Giảm nhập": "canh" };
const Z80 = 1.2816;

/* ---------------------------------------------------------------- định dạng số kiểu Việt Nam */
const nf = {};
function so(x, le = 0) {
  if (x === null || x === undefined || !isFinite(x)) return "–";
  const k = "f" + le;
  nf[k] = nf[k] || new Intl.NumberFormat("vi-VN", { minimumFractionDigits: le, maximumFractionDigits: le });
  return nf[k].format(x);
}
const pt = (x, le = 1, dau = false) => (x === null || x === undefined || !isFinite(x)) ? "–" : (dau && x > 0 ? "+" : "") + so(100 * x, le) + "%";
const trieu = (x, le = 1) => so(x / 1e6, le) + " triệu";
const ngay = s => s ? `${s.slice(8, 10)}/${s.slice(5, 7)}/${s.slice(0, 4)}` : "–";
const tong = a => a.reduce((s, v) => s + (v || 0), 0);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function muiTen(x, tot_khi_tang = true, le = 1) {
  if (x === null || !isFinite(x)) return `<span class="trung">–</span>`;
  const tot = tot_khi_tang ? x >= 0 : x <= 0;
  return `<span class="${Math.abs(x) < 1e-9 ? "trung" : tot ? "tang" : "giam"}">${x >= 0 ? "▲" : "▼"} ${pt(Math.abs(x), le)}</span>`;
}
function huyHieu(loai, chu) { return `<span class="huy-hieu ${loai}">${loai === "tot" ? "✓ " : loai === "xau" ? "⚠ " : loai === "canh" ? "! " : ""}${esc(chu)}</span>`; }
function khoang(f, ps, c) { const n = Z80 * Math.sqrt(ps + (c * f) ** 2); return [Math.max(f - n, 0), f + n]; }

/* ---------------------------------------------------------------- dữ liệu */
async function tai(ten, moi = false) {
  if (S.d[ten] && !moi) return S.d[ten];
  const r = await fetch(`du_lieu/${ten}.json`, { cache: "no-store" });
  if (!r.ok) throw new Error(`Không đọc được du_lieu/${ten}.json`);
  S.d[ten] = await r.json();
  return S.d[ten];
}
function taiCSV(ten, cot, dong) {
  const q = v => { const s = v === null || v === undefined ? "" : String(v); return /[",\n;]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const nd = "\ufeff" + [cot.map(q).join(","), ...dong.map(r => r.map(q).join(","))].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([nd], { type: "text/csv;charset=utf-8" }));
  a.download = ten; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

/* ---------------------------------------------------------------- khung thẻ và biểu đồ */
function the({ id, lop = "c12", tieu_de = "", phu = "", nguon = "", csv = null, bang = null, noi_dung = "", cao = 300, cong_cu = "" }) {
  if (csv) S.csv[id] = csv;
  const nut = (csv ? `<button class="nut nho" data-csv="${id}" title="Tải dữ liệu của hình này (CSV)">CSV</button>` : "")
    + (bang ? `<button class="nut nho" data-bang="${id}" title="Đổi giữa biểu đồ và bảng">Bảng</button>` : "");
  if (bang) S.csv["bang_" + id] = bang;
  return `<div class="the ${lop}" id="the-${id}">
    ${tieu_de ? `<div class="the-dau"><div class="tt"><h3>${tieu_de}</h3>${phu ? `<div class="phu-the">${phu}</div>` : ""}</div>
      <div class="the-cong-cu">${cong_cu}${nut}</div></div>` : ""}
    ${noi_dung || `<div class="bieu-do" id="${id}" style="height:${cao}px"></div><div class="bang-thay" id="bt-${id}" hidden></div>`}
    ${nguon ? `<div class="nguon-the">Nguồn: ${nguon}</div>` : ""}</div>`;
}
function kpi({ lop = "c3", nhan, so_lon, boi_canh = "", tooltip = "" }) {
  return `<div class="the kpi ${lop}" title="${esc(tooltip)}"><div class="nhan">${nhan}</div><div class="kpi-so">${so_lon}</div><div class="boi-canh">${boi_canh}</div></div>`;
}
function hon(a, b) {
  for (const k in b) {
    if (b[k] && typeof b[k] === "object" && !Array.isArray(b[k]) && a[k] && typeof a[k] === "object") hon(a[k], b[k]);
    else a[k] = b[k];
  }
  return a;
}
function nen() {
  return {
    font: { family: "Segoe UI, system-ui, sans-serif", size: 12, color: MAU.chu }, separators: ",.",
    margin: { l: 58, r: 18, t: 8, b: 38 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", showlegend: false,
    xaxis: { gridcolor: "#eef0f3", linecolor: MAU.xamNhat, zeroline: false, automargin: true, tickfont: { color: MAU.chuNhat } },
    yaxis: { gridcolor: "#eef0f3", linecolor: MAU.xamNhat, zeroline: false, automargin: true, tickfont: { color: MAU.chuNhat } },
    hoverlabel: { bgcolor: "#fff", bordercolor: MAU.xamNhat, font: { color: MAU.chu, size: 12 } },
    legend: { orientation: "h", y: 1.12, x: 0, font: { size: 11.5, color: MAU.chuNhat } },
  };
}
function ve(id, data, layout = {}) {
  const el = document.getElementById(id);
  if (!el) return;
  Plotly.react(el, data, hon(nen(), layout), { displayModeBar: false, responsive: true });
}
function resizeTab(tab) {
  document.querySelectorAll(`#p-${tab} .js-plotly-plot`).forEach(el => { try { Plotly.Plots.resize(el); } catch (e) { /* bỏ qua */ } });
}
function bangHTML(cot, dong, { so_cot = [], lop_dong = null } = {}) {
  return `<div class="bang-wrap"><table class="bang"><thead><tr>${cot.map((c, i) => `<th class="${so_cot.includes(i) ? "so" : ""}">${c}</th>`).join("")}</tr></thead>
    <tbody>${dong.map((r, j) => `<tr class="${lop_dong ? lop_dong(j) : ""}">${r.map((v, i) => `<td class="${so_cot.includes(i) ? "so" : ""}">${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
document.addEventListener("click", e => {
  const c = e.target.closest("[data-csv]");
  if (c) { const f = S.csv[c.dataset.csv]; if (f) { const [ten, cot, dong] = f(); taiCSV(ten, cot, dong); } return; }
  const b = e.target.closest("[data-bang]");
  if (b) {
    const id = b.dataset.bang, el = document.getElementById(id), bt = document.getElementById("bt-" + id);
    const dang_bang = !bt.hidden;
    if (!dang_bang) { const [, cot, dong] = S.csv["bang_" + id](); bt.innerHTML = bangHTML(cot, dong.map(r => r.map(v => typeof v === "number" ? so(v, Math.abs(v) < 100 ? 2 : 0) : esc(v)))); }
    bt.hidden = dang_bang; el.style.display = dang_bang ? "" : "none"; b.textContent = dang_bang ? "Bảng" : "Biểu đồ";
    if (dang_bang) Plotly.Plots.resize(el);
  }
});

/* ---------------------------------------------------------------- điều hướng */
const TABS = ["tong-quan", "de-xuat", "du-bao", "khai-pha", "chat-luong", "giam-sat", "phuong-phap"];
const VE_TAB = {};
function docHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (TABS.includes(p.get("tab"))) S.tab = p.get("tab");
  if (p.get("nbh")) S.nbh = p.get("nbh");
}
function ghiHash() { history.replaceState(null, "", `#tab=${S.tab}${S.nbh !== "tat_ca" ? "&nbh=" + S.nbh : ""}`); }
async function chonTab(t, ve_lai = false) {
  S.tab = t; ghiHash();
  document.querySelectorAll(".tabs [role=tab]").forEach(b => {
    const on = b.dataset.tab === t; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1;
  });
  TABS.forEach(x => { document.getElementById("p-" + x).hidden = x !== t; });
  const key = t + "|" + S.nbh;
  if (ve_lai || S.da_ve[t] !== key) {
    const p = document.getElementById("p-" + t);
    if (!S.da_ve[t]) p.innerHTML = `<div class="trong">Đang tải…</div>`;
    try { await VE_TAB[t](p); S.da_ve[t] = key; } catch (e) { console.error(e); p.innerHTML = `<div class="the trong">Lỗi khi vẽ trang: ${esc(e.message)}</div>`; }
  }
  requestAnimationFrame(() => resizeTab(t));
}
function tenNBH(ma) { const x = (S.d.tong_quan.nbh || []).find(n => String(n.ma_nha_ban_hang) === String(ma)); return x ? x.nha_ban_hang : `NBH ${ma}`; }
function capNhatChip() {
  const m = S.d.meta;
  document.getElementById("chip-dang-xem").textContent = `Đang xem: ${S.nbh === "tat_ca" ? "Tất cả nhà bán hàng" : tenNBH(S.nbh)} · quý tới từ ${ngay(m.quy_toi_tu)}`;
  document.getElementById("chip-dang-xem").title = document.getElementById("chip-dang-xem").textContent;
}

/* ================================================================ 1. TỔNG QUAN */
VE_TAB["tong-quan"] = async p => {
  const d = await tai("tong_quan"), m = d.meta, c = d.chuoi[S.nbh] || d.chuoi.tat_ca, T = d.tuan, cc = d.he_so_chung;
  const iq = T.map((_, i) => i).filter(i => c.qt_f[i] !== null);
  const f = tong(iq.map(i => c.qt_f[i])), ps = tong(iq.map(i => c.qt_v[i]));
  const [lo, hi] = khoang(f, ps, cc);
  const ck = tong(T.map((w, i) => (w >= d.cung_ky[0] && w <= d.cung_ky[1]) ? c.thuc[i] : 0));
  const ith = T.map((_, i) => i).filter(i => c.thuc[i] !== null);
  const gan = tong(ith.slice(-13).map(i => c.thuc[i]));
  const dg = d.danh_gia.find(r => r.thu_tu_ky === 5) || {};
  const cb = d.canh_bao.filter(r => !r.tham_chieu), vuot = cb.filter(r => !r.dat);
  const doi_ck = ck ? f / ck - 1 : null, doi_gan = gan ? f / gan - 1 : null;
  const pham_vi = S.nbh === "tat_ca" ? "toàn bộ 46 nhà bán hàng" : tenNBH(S.nbh);
  const kd = d.kpi_kd[S.nbh] || d.kpi_kd.tat_ca;
  const tieu = `Quý tới dự kiến ${trieu(f)}, ${doi_ck === null ? "" : (doi_ck >= 0 ? "tăng " : "giảm ") + pt(Math.abs(doi_ck)) + " so với cùng kỳ năm trước"}`;
  p.innerHTML = `
    <h2>${tieu}</h2>
    <p class="phu-de">13 tuần từ ${ngay(m.quy_toi_tu)} · ${pham_vi} · khoảng dự kiến 80%: ${so(lo / 1e6, 1)}–${so(hi / 1e6, 1)} triệu · dự báo lúc ${esc(m.thoi_diem_chay)}</p>
    <div class="luoi">
      ${kpi({ nhan: "Doanh thu dự kiến quý tới", so_lon: `${so(f / 1e6, 1)} <small>triệu</small>`,
        boi_canh: `8/10 trường hợp nằm trong ${so(lo / 1e6, 1)}–${so(hi / 1e6, 1)} triệu`, tooltip: "Tổng dự báo 13 tuần của mô hình trộn theo nhóm; khoảng 80% gộp phương sai từng chuỗi và phần sai số chung" })}
      ${kpi({ nhan: "So với cùng kỳ năm trước", so_lon: muiTen(doi_ck), boi_canh: `cùng kỳ ${ngay(d.cung_ky[0])}–${ngay(d.cung_ky[1])}: ${trieu(ck)} · so với 13 tuần qua ${muiTen(doi_gan)}` })}
      ${kpi({ nhan: "Sai số dự báo (điểm VN1, 4 quý 2023)", so_lon: `${so(dg.vn1_mo_hinh, 2)} <small>vs ${so(dg.vn1_naive, 2)} naive</small>`,
        boi_canh: `${muiTen(dg.vn1_mo_hinh / dg.vn1_naive - 1, false)} so với cách đơn giản (lặp tuần trước) · thấp hơn là tốt`,
        tooltip: "VN1 = MAE% + |Bias%| trên doanh thu mỗi quý 13 tuần, trung bình 4 quý kiểm tra 2023" })}
      ${kpi({ nhan: "Kiểm tra dữ liệu đầu vào (mốc gần nhất)", so_lon: vuot.length ? `${huyHieu("canh", vuot.length + " cảnh báo")}` : huyHieu("tot", "Đạt"),
        boi_canh: `${cb.length - vuot.length}/${cb.length} chỉ số trong ngưỡng · xem trang 6` })}
      ${the({ id: "tq-xu-huong", lop: "c8", tieu_de: "Doanh thu theo tuần: thực tế, dự báo kiểm tra 2023 và dự kiến quý tới",
        phu: "Xám: thực tế · xanh nét đứt: mô hình dự báo lại 4 quý 2023 (chưa thấy số thật) · xanh đậm + dải: quý tới, khoảng 80%",
        nguon: "fact_doanh_thu, fact_du_bao (vùng Gold)", cao: 330, csv: () => ["doanh_thu_theo_tuan.csv", ["tuan", "thuc_te", "du_bao_kiem_tra", "du_kien_quy_toi"], T.map((w, i) => [w, c.thuc[i], c.kt_f[i], c.qt_f[i]])] })}
      <div class="the c4"><div class="the-dau"><div class="tt"><h3>KPI kinh doanh và dự báo</h3><div class="phu-the">Năm 2023 · ${pham_vi}</div></div></div>
        <div id="tq-kpi-bang"></div><div class="nguon-the">Định nghĩa, công thức và tần suất: trang 7 · mục tiêu do nhóm đặt để minh hoạ</div></div>
      ${the({ id: "tq-nbh", lop: "c7", tieu_de: S.nbh === "tat_ca" ? "15 nhà bán hàng lớn nhất: dự kiến quý tới so với cùng kỳ" : "Các kho của " + tenNBH(S.nbh) + ": dự kiến quý tới so với cùng kỳ",
        phu: "Xám: cùng kỳ năm trước · xanh: dự kiến quý tới · nhãn: % thay đổi", nguon: "fact_du_bao, fact_doanh_thu", cao: 360, csv: () => S.csv_nbh() })}
      <div class="the c5"><div class="the-dau"><div class="tt"><h3>Cảnh báo dữ liệu trước khi dùng số dự kiến</h3><div class="phu-the">Mốc kiểm tra gần nhất ${cb[0] ? esc(cb[0].ten_moc) : ""}</div></div></div>
        <div id="tq-canh-bao"></div></div>
    </div>`;
  // biểu đồ xu hướng
  const qx = iq.map(i => T[i]), band = iq.map(i => khoang(c.qt_f[i], c.qt_v[i], cc));
  const kx = T.map((w, i) => c.kt_f[i] !== null ? w : null);
  ve("tq-xu-huong", [
    { x: T, y: c.thuc, mode: "lines", line: { color: MAU.xam, width: 1.8 }, name: "Thực tế", hovertemplate: "%{x|%d/%m/%Y}<br>Thực tế: %{y:,.0f}<extra></extra>" },
    { x: T, y: c.kt_f, mode: "lines", line: { color: MAU.nhan, width: 1.4, dash: "dot" }, name: "Dự báo kiểm tra 2023", hovertemplate: "%{x|%d/%m/%Y}<br>Dự báo kiểm tra: %{y:,.0f}<extra></extra>" },
    { x: qx, y: band.map(b => b[1]), mode: "lines", line: { width: 0 }, hoverinfo: "skip" },
    { x: qx, y: band.map(b => b[0]), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: MAU.nhanNhat, hoverinfo: "skip" },
    { x: qx, y: iq.map(i => c.qt_f[i]), mode: "lines", line: { color: MAU.nhan, width: 3 }, name: "Dự kiến quý tới",
      customdata: band, hovertemplate: "%{x|%d/%m/%Y}<br>Dự kiến: %{y:,.0f}<br>Khoảng 80%: %{customdata[0]:,.0f} – %{customdata[1]:,.0f}<extra></extra>" },
  ], {
    yaxis: { rangemode: "tozero", title: { text: "Doanh thu (đơn vị tiền)", font: { size: 11, color: MAU.chuNhat } } },
    xaxis: { type: "date", tickformat: "%m/%Y" },
    shapes: [{ type: "line", x0: m.quy_toi_tu, x1: m.quy_toi_tu, yref: "paper", y0: 0, y1: 1, line: { color: MAU.chuNhat, width: 1, dash: "dash" } }],
    annotations: [
      { x: m.quy_toi_tu, yref: "paper", y: 1, text: "Quý tới", showarrow: false, xanchor: "left", font: { size: 11, color: MAU.chuNhat }, xshift: 4 },
      { x: T[ith[ith.length - 1]], y: c.thuc[ith[ith.length - 1]], text: "Thực tế", showarrow: false, xanchor: "right", yshift: 14, font: { color: MAU.chuNhat, size: 11 } },
      { x: qx[Math.floor(qx.length / 2)], y: c.qt_f[iq[Math.floor(iq.length / 2)]], text: "<b>Dự kiến</b>", showarrow: false, yshift: 16, font: { color: MAU.nhan, size: 11 } },
    ],
  });
  // bảng KPI
  const vn1_ok = dg.vn1_mo_hinh < dg.vn1_naive;
  const hang = [
    ["Tăng trưởng doanh thu 2023", pt(kd.tang_truong, 1, true), "≥ +10%", kd.tang_truong >= 0.10],
    ["Tỷ trọng doanh thu sản phẩm mới", pt(kd.ty_trong_moi), "≥ 10%", kd.ty_trong_moi >= 0.10],
    ["Tỷ lệ chuỗi ngừng bán (TB 4 quý)", pt(kd.ngu_dong), "≤ 15%", kd.ngu_dong <= 0.15],
    ["Sai số dự báo VN1 (toàn bộ)", so(dg.vn1_mo_hinh, 2), `< naive ${so(dg.vn1_naive, 2)}`, vn1_ok],
    ["Độ phủ khoảng 80% (ô chuỗi-tuần)", pt(dg.do_phu_khoang_80), "75–90%", dg.do_phu_khoang_80 >= 0.75 && dg.do_phu_khoang_80 <= 0.9],
  ];
  document.getElementById("tq-kpi-bang").innerHTML = bangHTML(["Chỉ số", "Giá trị", "Mục tiêu", "Trạng thái"],
    hang.map(h => [h[0], `<b>${h[1]}</b>`, h[2], h[3] ? huyHieu("tot", "Đạt") : huyHieu("xau", "Chưa đạt")]), { so_cot: [1] });
  // theo NBH hoặc kho
  let rows;
  if (S.nbh === "tat_ca") rows = d.theo_nbh.map(r => ({ ten: tenNBH(r.ma_nha_ban_hang), dk: r.du_kien, ck: r.cung_ky }));
  else { const [cot, dong] = [d.theo_kho.cot, d.theo_kho.dong]; rows = dong.filter(r => String(r[0]) === String(S.nbh)).map(r => ({ ten: `Kho ${String(r[1]).padStart(3, "0")}`, dk: r[2], ck: r[3] })); }
  rows = rows.sort((a, b) => b.dk - a.dk).slice(0, 15).reverse();
  S.csv_nbh = () => ["du_kien_theo_" + (S.nbh === "tat_ca" ? "nha_ban_hang" : "kho") + ".csv", ["ten", "cung_ky", "du_kien_quy_toi", "thay_doi"], rows.slice().reverse().map(r => [r.ten, r.ck, r.dk, r.ck ? r.dk / r.ck - 1 : null])];
  ve("tq-nbh", [
    { y: rows.map(r => r.ten), x: rows.map(r => r.ck / 1e6), type: "bar", orientation: "h", marker: { color: MAU.xamNhat }, name: "Cùng kỳ", hovertemplate: "%{y}<br>Cùng kỳ: %{x:,.2f} triệu<extra></extra>" },
    { y: rows.map(r => r.ten), x: rows.map(r => r.dk / 1e6), type: "bar", orientation: "h", marker: { color: MAU.nhan }, name: "Dự kiến",
      text: rows.map(r => r.ck ? pt(r.dk / r.ck - 1, 0, true) : "mới"), textposition: "outside", cliponaxis: false, textfont: { size: 11, color: MAU.chuNhat },
      hovertemplate: "%{y}<br>Dự kiến: %{x:,.2f} triệu<extra></extra>" },
  ], { barmode: "group", bargap: 0.25, bargroupgap: 0.05, margin: { l: 70, r: 44 }, xaxis: { title: { text: "triệu đơn vị tiền", font: { size: 11 } }, rangemode: "tozero" } });
  // cảnh báo
  const ten_kh = { F1: "Rò rỉ thông tin tương lai", F2: "Thiếu dữ liệu", F3: "Dữ liệu trôi", F4: "Số liệu nhiễu" };
  const theo_f = {};
  cb.forEach(r => { (theo_f[r.ma_kieu_hong] = theo_f[r.ma_kieu_hong] || []).push(r); });
  document.getElementById("tq-canh-bao").innerHTML = Object.keys(theo_f).sort().map(k => {
    const x = theo_f[k], loi = x.filter(r => !r.dat);
    return `<div class="hang-loi"><span class="bieu-tuong" style="color:${loi.length ? MAU.canh : MAU.tot}">${loi.length ? "!" : "✓"}</span>
      <div><b>${k} · ${ten_kh[k] || ""}</b> ${loi.length ? huyHieu("canh", "Vượt ngưỡng") : huyHieu("tot", "Đạt")}<br>
      <span style="color:var(--chu-nhat);font-size:12.5px">${loi.length ? loi.map(r => `${esc(r.chi_tiet)}: ${so(r.gia_tri, 3)} (ngưỡng ${esc(r.dieu_kien)}) → ${esc(r.hanh_dong)}`).join("<br>") : x.map(r => esc(r.chi_so)).join("; ")}</span></div></div>`;
  }).join("") || `<div class="trong">Chưa có bảng giám sát kiểu hỏng.</div>`;
};

/* ================================================================ 2. ĐỀ XUẤT NHẬP HÀNG */
function lyDo(r, ng) {
  const p = [];
  if (r.thu_hang <= 100) p.push("thuộc 100 mặt hàng có doanh thu dự kiến lớn nhất");
  if (r.hd === "Nhập mới") p.push("quý trước chưa bán, dự kiến quý tới có bán");
  else if (isFinite(r.tang) && Math.abs(r.tang) >= ng) p.push(`dự kiến ${r.tang > 0 ? "tăng" : "giảm"} ${pt(Math.abs(r.tang), 0)} so với 13 tuần qua`);
  else p.push("doanh thu dự kiến gần mức quý trước");
  if (r.ck > 0 && r.f > 1.3 * r.ck) p.push("cao hơn cùng quý năm trước");
  if ((r.p90 - r.p10) / r.f >= 1.5) p.push("khó đoán: đã cộng thêm hàng dự phòng");
  p.push(S.d.de_xuat.kieu_ban[r.kb].toLowerCase());
  const t = p.join("; "); return t[0].toUpperCase() + t.slice(1);
}
function tinhDeXuat() {
  const dx = S.d.de_xuat, a = S.dx.a, ng = S.dx.nguong;
  if (!S.dx_dong) {
    const i = Object.fromEntries(dx.cot.map((c, k) => [c, k]));
    S.dx_dong = dx.dong.map(r => ({ thu_hang: r[i.thu_hang], ma: r[i.ma_chuoi], nbh: r[i.ma_nha_ban_hang], kho: r[i.ma_kho], sp: r[i.ma_san_pham],
      kb: r[i.ma_kieu_ban], ds13: r[i.doanh_so_13_tuan_truoc], dt13: r[i.doanh_thu_13_tuan_truoc], ck: r[i.doanh_thu_cung_quy_nam_truoc],
      f: r[i.du_bao_doanh_thu], p10: r[i.du_bao_p10], p90: r[i.du_bao_p90], gia: r[i.gia_gan_nhat] }));
  }
  for (const r of S.dx_dong) {
    r.de_xuat = Math.ceil(Math.max(r.f + a * (r.p90 - r.f), 0) / r.gia);
    r.tang = r.dt13 > 0 ? r.f / r.dt13 - 1 : NaN;
    r.hd = r.ds13 === 0 ? "Nhập mới" : r.tang >= ng ? "Nhập thêm" : r.tang <= -ng ? "Giảm nhập" : "Giữ mức";
  }
}
VE_TAB["de-xuat"] = async p => {
  const dx = await tai("de_xuat");
  if (S.dx.a === null) S.dx.a = dx.he_so_a;
  const kho_ds = [...new Set(dx.dong.filter(r => S.nbh === "tat_ca" || String(r[2]) === String(S.nbh)).map(r => r[3]))].sort((x, y) => x - y);
  if (S.dx.kho && !kho_ds.includes(+S.dx.kho)) S.dx.kho = "";
  p.innerHTML = `
    <h2 id="dx-tieu-de">Đề xuất nhập hàng quý tới</h2>
    <p class="phu-de">Mỗi dòng là một sản phẩm tại một kho. "Đề xuất có cho quý tới" = số sản phẩm nên có sẵn cho 13 tuần, đã cộng phần dự phòng; chưa trừ hàng tồn (VN1 không có dữ liệu tồn kho). Bấm một dòng để xem chi tiết.</p>
    <div class="luoi">
      <div class="the c3"><div class="dieu-khien">
        <div><label class="tieu" for="dx-a">Mức dự phòng: <span class="gia-tri-truot" id="dx-a-gt"></span></label>
          <input type="range" id="dx-a" min="0" max="3" step="0.1" value="${S.dx.a}">
          <div class="ghi-chu-truot" id="dx-a-hq"></div></div>
        <div><label class="tieu" for="dx-ng">Ngưỡng tăng/giảm để đổi hành động: <span class="gia-tri-truot" id="dx-ng-gt"></span></label>
          <input type="range" id="dx-ng" min="0.05" max="0.5" step="0.05" value="${S.dx.nguong}">
          <div class="ghi-chu-truot">Dự kiến tăng ≥ ngưỡng so với 13 tuần qua → Nhập thêm; giảm ≥ ngưỡng → Giảm nhập.</div></div>
        <div><label class="tieu">Hành động</label><div class="chips" id="dx-hd">${HANH_DONG.map(h => `<button aria-pressed="${S.dx.hd.has(h)}" data-hd="${h}">${h}</button>`).join("")}</div></div>
        <div><label class="tieu" for="dx-kb">Kiểu bán</label><select id="dx-kb" style="width:100%"><option value="">Tất cả</option>${dx.kieu_ban.map((k, i) => `<option value="${i}" ${String(S.dx.kb) === String(i) ? "selected" : ""}>${k}</option>`).join("")}</select></div>
        <div><label class="tieu" for="dx-kho">Kho</label><select id="dx-kho" style="width:100%"><option value="">Tất cả</option>${kho_ds.map(k => `<option value="${k}" ${String(S.dx.kho) === String(k) ? "selected" : ""}>Kho ${String(k).padStart(3, "0")}</option>`).join("")}</select></div>
        <div><label class="tieu" for="dx-tim">Mã sản phẩm hoặc mã chuỗi</label><input type="search" id="dx-tim" placeholder="vd. 1154 hoặc 0_3_1154" value="${esc(S.dx.tim)}" style="width:100%"></div>
        <button class="nut" id="dx-csv">⇩ Tải danh sách (CSV, mở bằng Excel)</button>
      </div></div>
      <div class="c9" style="display:flex;flex-direction:column;gap:16px;min-width:0">
        <div class="luoi" id="dx-kpi"></div>
        <div class="the"><div id="dx-bang"></div><div class="phan-trang" id="dx-trang"></div>
          <div class="nguon-the">Nguồn: uu_tien_nhap (scripts/15_du_bao_demo.py) · thứ tự ưu tiên = doanh thu dự kiến + phần tăng so với quý trước · lý do và hành động tính lại theo tham số bên trái</div></div>
      </div>
    </div>`;
  const capNhat = () => { S.dx.trang = 0; veDeXuat(); };
  document.getElementById("dx-a").oninput = e => { S.dx.a = +e.target.value; capNhat(); };
  document.getElementById("dx-ng").oninput = e => { S.dx.nguong = +e.target.value; capNhat(); };
  document.getElementById("dx-kb").onchange = e => { S.dx.kb = e.target.value; capNhat(); };
  document.getElementById("dx-kho").onchange = e => { S.dx.kho = e.target.value; capNhat(); };
  document.getElementById("dx-tim").oninput = e => { S.dx.tim = e.target.value.trim(); capNhat(); };
  document.getElementById("dx-hd").onclick = e => { const b = e.target.closest("[data-hd]"); if (!b) return; const h = b.dataset.hd;
    S.dx.hd.has(h) ? S.dx.hd.delete(h) : S.dx.hd.add(h); b.setAttribute("aria-pressed", S.dx.hd.has(h)); capNhat(); };
  document.getElementById("dx-csv").onclick = () => {
    const r = locDeXuat();
    taiCSV(`de_xuat_nhap_hang_a${S.dx.a}.csv`, ["Ưu tiên", "Mã chuỗi", "Mã sản phẩm", "Nhà bán hàng", "Kho", "Kiểu bán", "Hành động", "Đã bán 13 tuần qua (sp)",
      "Đề xuất có cho quý tới (sp)", "Doanh thu dự kiến", "Dự kiến P10", "Dự kiến P90", "Giá gần nhất", "Lý do"],
      r.map(x => [x.thu_hang, x.ma, x.sp, tenNBH(x.nbh), x.kho, dx.kieu_ban[x.kb], x.hd, Math.round(x.ds13), x.de_xuat, Math.round(x.f), Math.round(x.p10), Math.round(x.p90), x.gia, lyDo(x, S.dx.nguong)]));
  };
  veDeXuat();
};
function locDeXuat() {
  tinhDeXuat();
  const t = S.dx.tim.toLowerCase();
  return S.dx_dong.filter(r => (S.nbh === "tat_ca" || String(r.nbh) === String(S.nbh)) && (!S.dx.hd.size || S.dx.hd.has(r.hd))
    && (S.dx.kb === "" || String(r.kb) === String(S.dx.kb)) && (S.dx.kho === "" || String(r.kho) === String(S.dx.kho))
    && (!t || String(r.sp) === t.replace(/^0+/, "") || r.ma.toLowerCase().includes(t)));
}
function veDeXuat() {
  const dx = S.d.de_xuat, r = locDeXuat(), a = S.dx.a;
  const ia = dx.luoi_a.findIndex(x => Math.abs(x - a) < 1e-6);
  document.getElementById("dx-a-gt").textContent = so(a, 1);
  document.getElementById("dx-ng-gt").textContent = pt(S.dx.nguong, 0);
  document.getElementById("dx-a-hq").innerHTML = `Có sẵn = dự kiến + ${so(a, 1)} × (P90 − dự kiến).<br>Kiểm lại trên 4 quý 2023: <b>${pt(dx.phuc_vu[ia], 0)}</b> doanh thu thực tế được đủ hàng; lượng chuẩn bị bằng <b>${so(dx.ty_le_hang_so_thuc[ia], 2)}×</b> doanh thu thực bán.`;
  const dem = Object.fromEntries(HANH_DONG.map(h => [h, r.filter(x => x.hd === h).length]));
  const tong_f = tong(r.map(x => x.f));
  const kp = document.getElementById("dx-kpi");
  kp.innerHTML = kpi({ lop: "c4", nhan: "Mặt hàng trong danh sách · doanh thu dự kiến", so_lon: `${so(r.length)} <small>· ${trieu(tong_f)}</small>`,
    boi_canh: `đề xuất có sẵn ${so(tong(r.map(x => x.de_xuat)))} sản phẩm` })
    + HANH_DONG.map(h => kpi({ lop: "c2", nhan: h, so_lon: so(dem[h]), boi_canh: `${pt(r.length ? dem[h] / r.length : 0, 0)} danh sách` })).join("");
  document.getElementById("dx-tieu-de").textContent = r.length
    ? `${so(dem["Nhập mới"] + dem["Nhập thêm"])} mặt hàng nên nhập mới hoặc nhập thêm; ${so(dem["Giảm nhập"])} mặt hàng nên giảm nhập`
    : "Không có mặt hàng nào khớp bộ lọc";
  // sắp xếp + phân trang
  const [k, chieu] = S.dx.sap;
  const val = { thu_hang: x => x.thu_hang, sp: x => x.sp, kho: x => x.kho, kb: x => x.kb, hd: x => HANH_DONG.indexOf(x.hd), ds13: x => x.ds13, de_xuat: x => x.de_xuat, f: x => x.f, tang: x => isFinite(x.tang) ? x.tang : -9 };
  r.sort((x, y) => (val[k](x) - val[k](y)) * chieu);
  const max_f = Math.max(...r.map(x => x.f), 1), n = S.dx.moi_trang, tr = Math.min(S.dx.trang, Math.max(0, Math.ceil(r.length / n) - 1));
  S.dx.trang = tr;
  const trang = r.slice(tr * n, tr * n + n);
  const th = (key, ten, so_ = false) => `<th class="sap ${so_ ? "so" : ""}" data-sap="${key}">${ten}${k === key ? (chieu > 0 ? " ▲" : " ▼") : ""}</th>`;
  document.getElementById("dx-bang").innerHTML = `<div class="bang-wrap" style="max-height:520px"><table class="bang"><thead><tr>
    ${th("thu_hang", "Ưu tiên", true)}${th("sp", "Sản phẩm")}<th>Nhà bán hàng</th>${th("kho", "Kho")}${th("kb", "Kiểu bán")}${th("hd", "Hành động")}
    ${th("ds13", "Đã bán 13 tuần", true)}${th("de_xuat", "Đề xuất có cho quý tới", true)}${th("f", "Doanh thu dự kiến", true)}${th("tang", "So với 13 tuần qua", true)}<th>Lý do</th></tr></thead><tbody>
    ${trang.map(x => `<tr class="chon-duoc" data-ma="${x.ma}"><td class="so">${so(x.thu_hang)}</td><td>SP ${String(x.sp).padStart(5, "0")}</td><td>${esc(tenNBH(x.nbh))}</td>
      <td>${String(x.kho).padStart(3, "0")}</td><td style="white-space:nowrap"><span class="chu-thich-mau" style="background:${MAU_KB[x.kb]}"></span>${dx.kieu_ban[x.kb]}</td>
      <td>${huyHieu(MAU_HD[x.hd], x.hd)}</td><td class="so">${so(x.ds13)}</td><td class="so"><b>${so(x.de_xuat)}</b></td>
      <td class="so thanh-trong-o"><div class="t" style="width:${(x.f / max_f * 100).toFixed(1)}%"></div><span>${so(x.f)}</span></td>
      <td class="so">${isFinite(x.tang) ? muiTen(x.tang) : "mới"}</td><td style="min-width:260px">${esc(lyDo(x, S.dx.nguong))}</td></tr>`).join("")}
    </tbody></table></div>`;
  document.getElementById("dx-trang").innerHTML = `${so(r.length)} dòng · trang ${tr + 1}/${Math.max(1, Math.ceil(r.length / n))}
    <button class="nut nho" id="dx-truoc" ${tr === 0 ? "disabled" : ""}>‹ Trước</button><button class="nut nho" id="dx-sau" ${(tr + 1) * n >= r.length ? "disabled" : ""}>Sau ›</button>`;
  document.getElementById("dx-truoc").onclick = () => { S.dx.trang--; veDeXuat(); };
  document.getElementById("dx-sau").onclick = () => { S.dx.trang++; veDeXuat(); };
  document.querySelectorAll("#dx-bang th[data-sap]").forEach(e => e.onclick = () => {
    const key = e.dataset.sap; S.dx.sap = [key, S.dx.sap[0] === key ? -S.dx.sap[1] : (key === "thu_hang" || key === "sp" || key === "kho" ? 1 : -1)]; veDeXuat(); });
  document.querySelectorAll("#dx-bang tr[data-ma]").forEach(e => e.onclick = () => moChuoi(e.dataset.ma));
}
async function moChuoi(ma) {
  const nk = document.getElementById("ngan-keo"), than = document.getElementById("nk-than");
  const r = (S.dx_dong || []).find(x => x.ma === ma);
  document.getElementById("nk-tieu-de").textContent = r ? `SP ${String(r.sp).padStart(5, "0")} · Kho ${String(r.kho).padStart(3, "0")} · ${tenNBH(r.nbh)}` : ma;
  nk.hidden = false;
  than.innerHTML = r ? `<div class="dong-thong-tin">
      <div>Kiểu bán<b><span class="chu-thich-mau" style="background:${MAU_KB[r.kb]}"></span>${S.d.de_xuat.kieu_ban[r.kb]}</b></div>
      <div>Hành động<b>${r.hd}</b>ưu tiên ${so(r.thu_hang)}</div>
      <div>Đề xuất có cho quý tới<b>${so(r.de_xuat)} sp</b>đã bán 13 tuần qua: ${so(r.ds13)}</div>
      <div>Doanh thu dự kiến<b>${so(r.f)}</b>khoảng 80%: ${so(r.p10)}–${so(r.p90)}</div></div>
    <div class="hang-loi"><span class="bieu-tuong">i</span><div><b>Độ tin cậy:</b> ${DO_TIN[r.kb]}<br><b>Lý do đề xuất:</b> ${esc(lyDo(r, S.dx.nguong))}</div></div>` : "";
  than.innerHTML += `<div class="bieu-do" id="nk-bd" style="height:340px"><div class="trong">Đang tải lịch sử…</div></div>
    <div class="nguon-the">Xám: doanh thu thực tế · xanh nét đứt: dự báo lại 4 quý 2023 · xanh đậm + dải: quý tới (khoảng 80%) · dữ liệu lấy qua /api/chuoi</div>`;
  try {
    const x = await (await fetch(`/api/chuoi?ma=${encodeURIComponent(ma)}`)).json();
    if (x.loi) throw new Error(x.loi);
    const kt = x.du_bao.quy_toi.map(q => !q), qt = x.du_bao.quy_toi.map(q => !!q);
    const loc = (a, m) => a.map((v, i) => m[i] ? v : null);
    const qx = x.du_bao.tuan.filter((_, i) => qt[i]);
    document.getElementById("nk-bd").innerHTML = "";
    ve("nk-bd", [
      { x: x.tuan, y: x.doanh_thu, mode: "lines", line: { color: MAU.xam, width: 1.6 }, name: "Thực tế", hovertemplate: "%{x|%d/%m/%Y}: %{y:,.0f}<extra>Thực tế</extra>" },
      { x: x.du_bao.tuan, y: loc(x.du_bao.f, kt), mode: "lines", line: { color: MAU.nhan, width: 1.3, dash: "dot" }, connectgaps: false, hovertemplate: "%{x|%d/%m/%Y}: %{y:,.0f}<extra>Dự báo kiểm tra</extra>" },
      { x: qx, y: x.du_bao.hi.filter((_, i) => qt[i]), mode: "lines", line: { width: 0 }, hoverinfo: "skip" },
      { x: qx, y: x.du_bao.lo.filter((_, i) => qt[i]), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: MAU.nhanNhat, hoverinfo: "skip" },
      { x: qx, y: x.du_bao.f.filter((_, i) => qt[i]), mode: "lines", line: { color: MAU.nhan, width: 3 }, hovertemplate: "%{x|%d/%m/%Y}: %{y:,.0f}<extra>Dự kiến</extra>" },
    ], { yaxis: { rangemode: "tozero", title: { text: "Doanh thu tuần", font: { size: 11 } } }, xaxis: { type: "date", tickformat: "%m/%Y" } });
  } catch (e) {
    document.getElementById("nk-bd").innerHTML = `<div class="trong">Không lấy được lịch sử chuỗi (${esc(e.message)}). Hãy mở dashboard qua server.py.</div>`;
  }
}
document.getElementById("nk-dong").onclick = () => { document.getElementById("ngan-keo").hidden = true; };
document.addEventListener("keydown", e => { if (e.key === "Escape") { document.getElementById("ngan-keo").hidden = true; } });

/* ================================================================ 3. DỰ BÁO & ĐÁNH GIÁ */
VE_TAB["du-bao"] = async p => {
  const d = await tai("du_bao"), dg = d.danh_gia, tb = dg.find(r => r.thu_tu_ky === 5) || {}, ky = dg.filter(r => r.thu_tu_ky <= 4);
  const cai_thien = 1 - tb.vn1_mo_hinh / tb.vn1_naive;
  const bs = d.bootstrap;
  if (S.nbh !== "tat_ca") S.db.xem = "nbh_" + S.nbh; else if (S.db.xem.startsWith("nbh_")) S.db.xem = "tat_ca";
  p.innerHTML = `
    <h2>Mô hình trộn theo nhóm sai ít hơn cách làm đơn giản ${pt(cai_thien, 0)}, tốt hơn ở ${ky.filter(r => r.vn1_mo_hinh < r.vn1_naive).length}/4 quý 2023</h2>
    <p class="phu-de">Kiểm tra trên 4 quý 2023 (mỗi quý dự báo 13 tuần chỉ từ dữ liệu trước mốc) · VN1 = MAE% + |Bias%| trên doanh thu, thấp hơn là tốt · mô hình chọn trên 4 quý 2022</p>
    <div class="luoi">
      ${kpi({ nhan: "Điểm VN1 của mô hình (TB 4 quý 2023)", so_lon: so(tb.vn1_mo_hinh, 2), boi_canh: `MAE ${so(tb.mae_pct, 1)}% · Bias ${so(tb.bias_pct, 1, true)}%`, tooltip: "Mô hình cuối: trộn GBM, Chronos-2, naive, TSB với trọng số riêng cho từng nhóm nhu cầu" })}
      ${kpi({ nhan: "Mốc so sánh: naive (lặp tuần trước)", so_lon: so(tb.vn1_naive, 2), boi_canh: `${muiTen(tb.vn1_mo_hinh / tb.vn1_naive - 1, false, 1)} sai số khi dùng mô hình` })}
      ${kpi({ nhan: `Ô V2 × Trộn (${so(bs.diem_goc.C, 2)}) so với SOTA, bootstrap 95%`, so_lon: `${so(bs.so_sanh["C:S1"].chenh_lech, 2)} <small>điểm vs Moirai FT</small>`,
        boi_canh: `KTC95 [${so(bs.so_sanh["C:S1"].ktc95[0], 2)}; ${so(bs.so_sanh["C:S1"].ktc95[1], 2)}] · vs TiRex ${so(bs.so_sanh["C:S2"].chenh_lech, 2)}`, tooltip: `Bootstrap ghép cặp theo chuỗi, ${bs.B} lần, seed ${bs.seed}. Kiểm định trên ô V2 × Trộn của bảng thực nghiệm (số đã khoá), không phải lần chạy hiện tại.` })}
      ${kpi({ nhan: "Độ phủ khoảng dự báo 80%", so_lon: pt(tb.do_phu_khoang_80, 0), boi_canh: `mục tiêu ≈ 80% · ô vượt P90: ${pt(tb.ty_le_vuot_p90, 1)}` })}
      ${the({ id: "db-dv", lop: "c8", tieu_de: "Dự báo bám sát thực tế ở cả bốn quý 2023", phu: "Xám: thực tế · xanh: dự báo của mô hình · dải: khoảng 80% (P10–P90) · đường dọc: mốc dự báo",
        nguon: "fact_du_bao (4 mốc kiểm tra)", cao: 330, cong_cu: `<select id="db-xem" title="Chọn phạm vi">${["tat_ca"].concat(d.kieu_ban.slice(0, 5).map((_, i) => "kb_" + i)).map(k => `<option value="${k}" ${S.db.xem === k ? "selected" : ""}>${k === "tat_ca" ? "Tất cả" : d.kieu_ban[+k.slice(3)]}</option>`).join("")}${S.nbh !== "tat_ca" ? `<option value="nbh_${S.nbh}" selected>${esc(tenNBH(S.nbh))}</option>` : ""}</select>
          <label style="font-size:12px;color:var(--chu-nhat)"><input type="checkbox" id="db-naive" ${S.db.naive ? "checked" : ""}> naive</label>`,
        csv: () => { const x = d.dv[S.db.xem] || d.dv.tat_ca; return ["du_bao_vs_thuc_te_2023.csv", ["tuan", "thuc_te", "du_bao", "p10", "p90", "naive"], d.tuan_kt.map((w, i) => [w, x.t[i], x.f[i], x.lo[i], x.hi[i], x.n[i]])]; } })}
      ${the({ id: "db-ky", lop: "c4", tieu_de: "Quý nào mô hình cũng thấp hơn naive", phu: "Điểm VN1 từng quý 2023 · xám: naive · xanh: mô hình", nguon: "danh_gia_du_bao", cao: 330,
        bang: () => ["", ["Kỳ", "VN1 mô hình", "VN1 naive", "MAE%", "Bias%"], ky.map(r => [r.ky, r.vn1_mo_hinh, r.vn1_naive, r.mae_pct, r.bias_pct])] })}
      <div class="the c12"><div class="the-dau"><div class="tt"><h3>Bảng thực nghiệm: cách xử lý dữ liệu × mô hình (điểm VN1, thấp hơn là tốt)</h3>
        <div class="phu-de" style="margin:0">Mỗi ô: ${S.db.tap === "test" ? "kiểm tra 2023 (xác thực 2022)" : "xác thực 2022 (kiểm tra 2023)"} · màu đậm hơn = tốt hơn trong cùng bảng · <b>đậm</b> = tốt nhất của hàng · cột Naive là mốc so sánh · khung xanh = cấu hình cuối (V2 × Trộn)</div></div>
        <div class="the-cong-cu"><div class="chuyen" id="db-tap"><button aria-pressed="${S.db.tap === "test"}" data-tap="test">Kiểm tra 2023</button><button aria-pressed="${S.db.tap === "val"}" data-tap="val">Xác thực 2022</button></div>
        <button class="nut nho" data-csv="db-mt">CSV</button></div></div>
        <div id="db-ma-tran"></div><div class="nguon-the">Nguồn: bảng thực nghiệm của nhóm (ket_qua_tung_o.csv) · "=V2" là không đổi so với hàng V2 · – là không chạy · † S3 chấm trên tập con chuỗi ngắt quãng nên không so được trực tiếp</div></div>
      ${the({ id: "db-nhom", lop: "c6", tieu_de: "Nhóm bán đều dễ đoán nhất; sản phẩm mới và hàng bán thưa khó nhất", phu: "Điểm VN1 theo kiểu bán · xám: naive · xanh: mô hình · nhãn: tỷ trọng doanh thu 2023",
        nguon: "fact_du_bao", cao: 300, bang: () => ["", ["Kiểu bán", "VN1 mô hình", "VN1 naive", "Tỷ trọng doanh thu", "Bias%"], d.theo_nhom.map(r => [r.ten, r.vn1, r.vn1_naive, r.ty_trong_dt, r.bias])] })}
      ${the({ id: "db-bs", lop: "c6", tieu_de: "Hơn hẳn hai mô hình SOTA: khoảng tin cậy 95% nằm trọn bên trái 0", phu: `Ô V2 × Trộn (hàng C, ${so(bs.diem_goc.C, 2)}) − SOTA, bootstrap ghép cặp ${bs.B} lần · âm = mô hình của nhóm tốt hơn`,
        nguon: "bootstrap_ket_qua.json", cao: 300 })}
      ${the({ id: "db-tam", lop: "c6", tieu_de: "Sai số tăng dần khi dự báo xa hơn, nhưng luôn thấp hơn naive", phu: "MAE% theo tầm dự báo (tuần thứ h sau mốc) · xám: naive · xanh: mô hình", nguon: "fact_du_bao", cao: 280,
        csv: () => ["sai_so_theo_tam.csv", ["tam", "mae_mo_hinh", "bias_mo_hinh", "mae_naive"], d.theo_tam.map(r => [r.tam_du_bao, r.mae, r.bias, r.mae_naive])] })}
      ${the({ id: "db-tt", lop: "c6", tieu_de: "Mức doanh thu gần đây quyết định dự báo nhiều nhất", phu: "12 đặc trưng quan trọng nhất của GBM (mức tăng sai số khi xáo trộn đặc trưng)", nguon: "muc_quan_trong (mô hình mốc 09/10/2023)", cao: 280 })}
      ${the({ id: "db-ts", lop: "c6", tieu_de: "Mỗi nhóm nhu cầu trộn các mô hình theo tỷ lệ riêng", phu: "Trọng số trộn (chọn trên 4 quý xác thực 2022)", nguon: "mo_hinh/trong_so_tron.json", cao: 260 })}
      ${the({ id: "db-tap-trung", lop: "c6", tieu_de: `1% chuỗi gây ra ${pt(d.tap_trung.top_1, 0)} tổng sai số`, phu: "Phần sai số tuyệt đối do nhóm chuỗi sai nhiều nhất gây ra → nên rà soát thủ công nhóm nhỏ này", nguon: "fact_du_bao", cao: 260 })}
    </div>`;
  veDuBaoChart(d);
  document.getElementById("db-xem").onchange = e => { S.db.xem = e.target.value; veDuBaoChart(d); };
  document.getElementById("db-naive").onchange = e => { S.db.naive = e.target.checked; veDuBaoChart(d); };
  document.getElementById("db-tap").onclick = e => { const b = e.target.closest("[data-tap]"); if (!b) return; S.db.tap = b.dataset.tap; S.da_ve["du-bao"] = null; chonTab("du-bao"); };
  ve("db-ky", [
    { x: ky.map(r => r.ky.replace(/ \(.*/, "")), y: ky.map(r => r.vn1_naive), type: "bar", marker: { color: MAU.xamNhat }, name: "Naive", text: ky.map(r => so(r.vn1_naive, 1)), textposition: "outside", textfont: { size: 11, color: MAU.chuNhat }, hovertemplate: "%{x}: %{y:,.2f}<extra>Naive</extra>" },
    { x: ky.map(r => r.ky.replace(/ \(.*/, "")), y: ky.map(r => r.vn1_mo_hinh), type: "bar", marker: { color: MAU.nhan }, name: "Mô hình", text: ky.map(r => so(r.vn1_mo_hinh, 1)), textposition: "outside", textfont: { size: 11, color: MAU.nhan }, hovertemplate: "%{x}: %{y:,.2f}<extra>Mô hình</extra>" },
  ], { barmode: "group", yaxis: { rangemode: "tozero", title: { text: "Điểm VN1", font: { size: 11 } } }, xaxis: { ticktext: ky.map(r => r.ky.replace(/^Kỳ (\d) \((\d\d)\/(\d\d)\/(\d{4})\)$/, "Q$1/$4")), tickvals: ky.map(r => r.ky.replace(/ \(.*/, "")) } });
  veMaTran(d);
  const nh = d.theo_nhom.filter(r => r.ma <= 4).sort((a, b) => b.ty_trong_dt - a.ty_trong_dt);
  ve("db-nhom", [
    { y: nh.map(r => r.ten), x: nh.map(r => r.vn1_naive), type: "bar", orientation: "h", marker: { color: MAU.xamNhat }, hovertemplate: "%{y}: %{x:,.1f}<extra>Naive</extra>" },
    { y: nh.map(r => r.ten), x: nh.map(r => r.vn1), type: "bar", orientation: "h", marker: { color: MAU.nhan }, text: nh.map(r => `${so(r.vn1, 1)} · ${pt(r.ty_trong_dt, 0)} DT`), textposition: "outside", cliponaxis: false, textfont: { size: 11 }, hovertemplate: "%{y}: %{x:,.1f}<extra>Mô hình</extra>" },
  ], { barmode: "group", yaxis: { autorange: "reversed" }, xaxis: { rangemode: "tozero", title: { text: "Điểm VN1", font: { size: 11 } } }, margin: { r: 90 } });
  const ss = [["C:S2", "so với TiRex (S2)"], ["C:S1", "so với Moirai FT (S1)"]];
  ve("db-bs", [
    { x: ss.map(s => bs.so_sanh[s[0]].chenh_lech), y: ss.map(s => s[1]), mode: "markers+text", type: "scatter", marker: { color: MAU.nhan, size: 11 },
      error_x: { type: "data", symmetric: false, array: ss.map(s => bs.so_sanh[s[0]].ktc95[1] - bs.so_sanh[s[0]].chenh_lech), arrayminus: ss.map(s => bs.so_sanh[s[0]].chenh_lech - bs.so_sanh[s[0]].ktc95[0]), color: MAU.nhan, thickness: 2.2, width: 6 },
      text: ss.map(s => `${so(bs.so_sanh[s[0]].chenh_lech, 2)}  [${so(bs.so_sanh[s[0]].ktc95[0], 2)}; ${so(bs.so_sanh[s[0]].ktc95[1], 2)}]`), textposition: "top center", textfont: { size: 11.5 },
      hovertemplate: "%{y}: %{x:,.2f}<extra></extra>" },
  ], { xaxis: { range: [-13, 3], zeroline: true, zerolinecolor: MAU.chuNhat, zerolinewidth: 1.2, title: { text: "Chênh lệch điểm VN1 (âm = nhóm tốt hơn)", font: { size: 11 } } }, yaxis: { range: [-0.7, 1.7] }, margin: { l: 150 },
    annotations: [{ x: -12.8, y: 1.6, text: "← mô hình của nhóm tốt hơn", showarrow: false, xanchor: "left", font: { size: 11, color: MAU.tot } },
      { x: 0.2, y: 1.6, text: "kém hơn →", showarrow: false, xanchor: "left", font: { size: 11, color: MAU.chuNhat } },
      { x: -12.8, y: -0.55, xanchor: "left", showarrow: false, font: { size: 11, color: MAU.chuNhat }, text: `C = ${so(bs.diem_goc.C, 2)} · Moirai FT = ${so(bs.diem_goc.S1, 2)} · TiRex = ${so(bs.diem_goc.S2, 2)} · C tốt hơn ở 4/4 quý` }] });
  ve("db-tam", [
    { x: d.theo_tam.map(r => r.tam_du_bao), y: d.theo_tam.map(r => r.mae_naive), mode: "lines+markers", line: { color: MAU.xam }, marker: { size: 5 }, hovertemplate: "Tuần %{x}: %{y:,.1f}%<extra>Naive</extra>" },
    { x: d.theo_tam.map(r => r.tam_du_bao), y: d.theo_tam.map(r => r.mae), mode: "lines+markers", line: { color: MAU.nhan, width: 2.4 }, marker: { size: 6 }, hovertemplate: "Tuần %{x}: %{y:,.1f}%<extra>Mô hình</extra>" },
  ], { xaxis: { dtick: 1, title: { text: "Tầm dự báo (tuần)", font: { size: 11 } } }, yaxis: { rangemode: "tozero", title: { text: "MAE%", font: { size: 11 } } },
    annotations: [{ x: 13, y: d.theo_tam[12].mae_naive, text: "naive", xanchor: "left", showarrow: false, font: { color: MAU.chuNhat, size: 11 }, xshift: 4 },
      { x: 13, y: d.theo_tam[12].mae, text: "mô hình", xanchor: "left", showarrow: false, font: { color: MAU.nhan, size: 11 }, xshift: 4 }], margin: { r: 60 } });
  const mq = d.muc_quan_trong.slice(0, 12).reverse();
  ve("db-tt", [{ y: mq.map(r => r.ten_dac_trung || r.dac_trung), x: mq.map(r => r.muc_tang_sai_so), type: "bar", orientation: "h",
    marker: { color: mq.map((_, i) => i >= mq.length - 3 ? MAU.nhan : MAU.xamNhat) }, hovertemplate: "%{y}: %{x:.4f}<extra></extra>" }],
  { xaxis: { rangemode: "tozero", title: { text: "Mức tăng sai số khi xáo trộn", font: { size: 11 } } }, margin: { l: 200 } });
  const nhom_ts = Object.keys(d.trong_so.theo_nhom), tps = ["gbm", "C2", "naive", "tsb_a0.2"];
  ve("db-ts", tps.map(t => ({ y: nhom_ts.map(n => TEN_NHOM[n] || n), x: nhom_ts.map(n => (d.trong_so.theo_nhom[n][t] || 0) * 100), type: "bar", orientation: "h", name: TEN_TP[t],
    marker: { color: MAU_TP[t] }, text: nhom_ts.map(n => (d.trong_so.theo_nhom[n][t] || 0) >= 0.1 ? TEN_TP[t] + " " + so((d.trong_so.theo_nhom[n][t]) * 100, 0) + "%" : ""), textposition: "inside", insidetextanchor: "middle",
    textfont: { color: "#fff", size: 11 }, hovertemplate: "%{y} · " + TEN_TP[t] + ": %{x:.0f}%<extra></extra>" })),
  { barmode: "stack", yaxis: { autorange: "reversed" }, xaxis: { range: [0, 100], ticksuffix: "%" }, margin: { l: 130 } });
  const tt = [["1% chuỗi sai nhất", d.tap_trung.top_1], ["5% chuỗi sai nhất", d.tap_trung.top_5], ["20% chuỗi sai nhất", d.tap_trung.top_20]];
  ve("db-tap-trung", [{ y: tt.map(t => t[0]), x: tt.map(t => t[1] * 100), type: "bar", orientation: "h", marker: { color: [MAU.nhan, MAU.xam, MAU.xamNhat] },
    text: tt.map(t => pt(t[1], 0) + " sai số"), textposition: "outside", cliponaxis: false, hovertemplate: "%{y}: %{x:.1f}%<extra></extra>" }],
  { xaxis: { range: [0, 110], ticksuffix: "%" }, yaxis: { autorange: "reversed" }, margin: { l: 130, r: 70 } });
};
function veDuBaoChart(d) {
  const x = d.dv[S.db.xem] || d.dv.tat_ca, T = d.tuan_kt;
  const tr = [
    { x: T, y: x.hi, mode: "lines", line: { width: 0 }, hoverinfo: "skip" },
    { x: T, y: x.lo, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: MAU.nhanNhat, hoverinfo: "skip" },
    { x: T, y: x.t, mode: "lines", line: { color: MAU.xam, width: 2 }, name: "Thực tế", hovertemplate: "%{x|%d/%m/%Y}<br>Thực tế: %{y:,.0f}<extra></extra>" },
    { x: T, y: x.f, mode: "lines", line: { color: MAU.nhan, width: 2.4 }, name: "Mô hình", hovertemplate: "%{x|%d/%m/%Y}<br>Dự báo: %{y:,.0f}<extra></extra>" },
  ];
  if (S.db.naive) tr.push({ x: T, y: x.n, mode: "lines", line: { color: MAU.chuNhat, width: 1, dash: "dash" }, name: "Naive", hovertemplate: "%{x|%d/%m/%Y}<br>Naive: %{y:,.0f}<extra></extra>" });
  ve("db-dv", tr, { xaxis: { type: "date", tickformat: "%m/%Y" }, yaxis: { rangemode: "tozero", title: { text: "Doanh thu tuần", font: { size: 11 } } },
    shapes: d.moc_kt.map(m => ({ type: "line", x0: m, x1: m, yref: "paper", y0: 0, y1: 1, line: { color: MAU.xamNhat, width: 1, dash: "dot" } })),
    annotations: [{ x: T[T.length - 1], y: x.t[T.length - 1], text: "thực tế", xanchor: "left", showarrow: false, font: { color: MAU.chuNhat, size: 11 }, xshift: 4 },
      { x: T[T.length - 1], y: x.f[T.length - 1], text: "<b>mô hình</b>", xanchor: "left", showarrow: false, font: { color: MAU.nhan, size: 11 }, xshift: 4, yshift: -12 }], margin: { r: 64 } });
}
function veMaTran(d) {
  const k = S.db.tap === "test" ? 0 : 1, M = d.mo_hinh;
  const tat = d.ma_tran.flatMap(r => M.map(m => r[m] && r[m][k])).filter(v => v !== null && v !== undefined && v < 100);
  const mn = Math.min(...tat), mx = Math.max(...tat);
  let buoc_truoc = "";
  const dong = [];
  for (const r of d.ma_tran) {
    if (r.buoc !== buoc_truoc && r.buoc !== "Pipeline") dong.push(`<tr class="nhom"><td colspan="${M.length + 2}">${esc(r.buoc)}</td></tr>`);
    buoc_truoc = r.buoc;
    const vals = M.map(m => r[m] && r[m][k]).filter(v => v !== null && v !== undefined);
    const tot_nhat = vals.length ? Math.min(...vals) : null;
    dong.push(`<tr class="${r.hang === "V2" ? "noi-bat" : ""}"><td><b>${r.hang}</b></td><td style="min-width:220px">${esc(r.mo_ta)}</td>${M.map(m => {
      const c = r[m]; if (!c) return `<td class="so" style="color:var(--chu-mo)">–</td>`;
      if (c[0] === null && c[1] === null) return `<td class="so" style="color:var(--chu-mo)" title="${esc(c[2])}">${esc(c[2])}</td>`;
      const v = c[k], w = c[1 - k], t = v === null ? 0 : Math.max(0, Math.min(1, (mx - v) / (mx - mn)));
      const khung = r.hang === "V2" && m === "Trộn" ? "outline:2px solid var(--nhan);outline-offset:-2px;" : "";
      return `<td class="so ${v === tot_nhat ? "dam" : ""}" style="background:rgba(29,95,214,${(0.04 + 0.42 * t ** 1.4).toFixed(3)});${khung}" title="${r.hang} × ${m}: kiểm tra ${so(c[0], 2)}, xác thực ${so(c[1], 2)}${r.hang === "S3" ? " (tập con †)" : ""}">${so(v, 2)}${r.hang === "S3" ? "†" : ""} <span style="color:var(--chu-nhat);font-weight:400">(${so(w, 2)})</span></td>`;
    }).join("")}</tr>`);
  }
  document.getElementById("db-ma-tran").innerHTML = `<div class="bang-wrap" style="max-height:470px"><table class="bang"><thead><tr><th>Hàng</th><th>Cách xử lý</th>${M.map(m => `<th class="so">${m === "Naive" ? "Naive (mốc)" : m}</th>`).join("")}</tr></thead><tbody>${dong.join("")}</tbody></table></div>`;
  S.csv["db-mt"] = () => ["bang_thuc_nghiem.csv", ["hang", "cach_xu_ly", ...M.flatMap(m => [m + " kiểm tra", m + " xác thực"])],
    d.ma_tran.map(r => [r.hang, r.mo_ta, ...M.flatMap(m => r[m] ? [r[m][0], r[m][1]] : [null, null])])];
}

/* ================================================================ 4. KHAI PHÁ DỮ LIỆU */
VE_TAB["khai-pha"] = async p => {
  const d = await tai("khai_pha"), cum = d.cum, A = cum.A_origin1, B = cum.clusters_origin1;
  const st = cum.stability, ari_on = Object.values(st).map(x => x.ari_A);
  p.innerHTML = `
    <h2>Doanh thu tập trung ở số ít chuỗi bán đều: ${pt(A.smooth.share_series, 0)} chuỗi tạo ${pt(A.smooth.share_revenue_last52, 0)} doanh thu</h2>
    <p class="phu-de">Hai cách phân nhóm bổ sung cho nhau: (A) quy tắc Syntetos–Boylan theo ADI/CV² để chọn cách dự báo; (B) K-means trên 11 đặc trưng chuỗi để hiểu hồ sơ bán hàng · tính ở mốc kiểm tra đầu (09/01/2023)</p>
    <div class="luoi">
      ${kpi({ nhan: "Chuỗi đủ lịch sử để phân nhóm", so_lon: so(cum.eligibility_by_origin["1"].eligible), boi_canh: `còn ${so(cum.eligibility_by_origin["1"].new)} chuỗi mới, ${so(cum.eligibility_by_origin["1"].dormant)} ngừng bán` })}
      ${kpi({ nhan: "Số cụm K-means chọn", so_lon: `k = ${cum.final_k}`, boi_canh: `silhouette ${so(cum.final_silhouette, 3)} · Davies–Bouldin thấp và cụm nhỏ nhất ≥ 5%` })}
      ${kpi({ nhan: "Hai cách phân nhóm khác nhau (ARI A–B)", so_lon: so(cum.ari_A_vs_B_origin1, 2), boi_canh: "gần 0 = hai cách nhìn khác nhau, nên dùng cả hai" })}
      ${kpi({ nhan: "Nhãn nhóm ổn định giữa các quý (ARI)", so_lon: so(Math.min(...ari_on), 2) + "–" + so(Math.max(...ari_on), 2), boi_canh: `chỉ ${pt(Math.max(...Object.values(st).map(x => x.switch_share_A)), 0)} chuỗi đổi nhóm mỗi quý` })}
      ${the({ id: "kp-sb", lop: "c6", tieu_de: "Phân nhóm nhu cầu Syntetos–Boylan: bốn vùng theo ADI và CV²", phu: `Mỗi điểm một chuỗi (mẫu ${so(d.phan_tan.adi.length)} / ${so(d.phan_tan.n)}) · ngưỡng ADI 1,32 và CV² 0,49 · trục log`, nguon: "fact_doanh_thu (ma_kieu_ban tại tuần cuối)", cao: 360 })}
      ${the({ id: "kp-quy", lop: "c6", tieu_de: "Cơ cấu doanh thu theo kiểu bán qua các quý", phu: "Tỷ trọng mỗi quý (100%) · nhãn kiểu bán là trạng thái đầu quý, tính chỉ từ dữ liệu trước đó",
        nguon: "fact_doanh_thu × dim_thoi_gian", cao: 360, cong_cu: `<div class="chuyen" id="kp-theo"><button aria-pressed="${S.kp.kb_theo === "dt"}" data-v="dt">Doanh thu</button><button aria-pressed="${S.kp.kb_theo === "n"}" data-v="n">Số chuỗi</button></div>`,
        csv: () => ["kieu_ban_theo_quy.csv", ["quy", "kieu_ban", "so_chuoi", "doanh_thu"], d.kb_quy.map(r => [r.quy, d.kieu_ban[r.ma_kieu_ban], r.n, r.dt])] })}
      <div class="the c7"><div class="the-dau"><div class="tt"><h3>Hồ sơ 5 cụm K-means: cụm B1 nhỏ nhưng mang phần lớn doanh thu</h3><div class="phu-the">Trung vị đặc trưng mỗi cụm · thanh = tỷ trọng</div></div><div class="the-cong-cu"><button class="nut nho" data-csv="kp-cum">CSV</button></div></div>
        <div id="kp-cum-bang"></div><div class="nguon-the">Nguồn: reports/cluster/cluster_numbers.json (03_cluster.py)</div></div>
      ${the({ id: "kp-k", lop: "c5", tieu_de: "Chọn số cụm: k = 5 cân bằng chất lượng và kích thước cụm", phu: "Silhouette (cao tốt) và Davies–Bouldin (thấp tốt) của K-means và Ward", nguon: "cluster_numbers.json", cao: 290 })}
      ${the({ id: "kp-cheo", lop: "c6", tieu_de: "Mỗi nhóm A tách thành nhiều cụm B: nhóm thất thường chia ra mùa vụ và chủ lực", phu: "Số chuỗi theo nhóm A (hàng) × cụm B (cột) · mốc 09/01/2023", nguon: "cluster_numbers.json", cao: 300 })}
      <div class="the c6"><div class="the-dau"><div class="tt"><h3>Phát hiện ngoại lai: luật kiểm tra giá và số lượng bất thường</h3><div class="phu-the">Ô vi phạm được gắn cờ cho mô hình, không xoá (thử thay thế ngoại lai: xem hàng O1–O5 ở trang 3)</div></div></div>
        <div id="kp-nl"></div><div class="nguon-the">Nguồn: cldl_luat (notebook 04_chat_luong_du_lieu)</div></div>
      <div class="the c12"><div class="the-dau"><div class="tt"><h3>Từ khai phá đến hành động</h3><div class="phu-the">Phát hiện → hành động → chỉ số theo dõi → giới hạn</div></div></div><div id="kp-hanh-dong"></div></div>
    </div>`;
  // Syntetos-Boylan
  const pt_ = d.phan_tan, tr = [];
  for (let k = 0; k < 4; k++) {
    const ii = pt_.kb.map((v, i) => v === k ? i : -1).filter(i => i >= 0);
    tr.push({ x: ii.map(i => pt_.adi[i]), y: ii.map(i => Math.max(pt_.cv2[i], 0.003)), mode: "markers", type: "scattergl", name: d.kieu_ban[k],
      marker: { color: MAU_KB[k], size: 4, opacity: 0.5 }, hovertemplate: `${d.kieu_ban[k]}<br>ADI %{x:.2f} · CV² %{y:.2f}<extra></extra>` });
  }
  ve("kp-sb", tr, { xaxis: { type: "log", title: { text: "ADI: khoảng cách trung bình giữa hai lần bán (tuần)", font: { size: 11 } } },
    yaxis: { type: "log", title: { text: "CV²: độ biến động lượng bán", font: { size: 11 } } },
    shapes: [{ type: "line", x0: 1.32, x1: 1.32, yref: "paper", y0: 0, y1: 1, line: { color: MAU.chuNhat, dash: "dash", width: 1 } },
      { type: "line", y0: 0.49, y1: 0.49, xref: "paper", x0: 0, x1: 1, line: { color: MAU.chuNhat, dash: "dash", width: 1 } }],
    annotations: [["Bán đều", 0.02, 0.04, 0], ["Bán thất thường", 0.02, 0.97, 1], ["Lâu lâu mới bán", 0.98, 0.04, 2], ["Thưa và thất thường", 0.98, 0.97, 3]]
      .map(([t, x, y, k]) => ({ xref: "paper", yref: "paper", x, y, text: `<b>${t}</b>`, showarrow: false, xanchor: x < 0.5 ? "left" : "right", font: { color: MAU_KB[k], size: 12 }, bgcolor: "rgba(255,255,255,.8)" })) });
  const veQuy = () => {
    const quy = [...new Set(d.kb_quy.map(r => r.quy))].sort(), key = S.kp.kb_theo;
    const tong_q = Object.fromEntries(quy.map(q => [q, tong(d.kb_quy.filter(r => r.quy === q).map(r => r[key]))]));
    ve("kp-quy", [0, 1, 2, 3, 4, 5, 6].map(k => ({ x: quy.map(q => `Q${q % 10}/${Math.floor(q / 10)}`), y: quy.map(q => { const r = d.kb_quy.find(x => x.quy === q && x.ma_kieu_ban === k); return r ? r[key] / tong_q[q] * 100 : 0; }),
      type: "bar", name: d.kieu_ban[k], marker: { color: MAU_KB[k] }, hovertemplate: `${d.kieu_ban[k]}: %{y:.1f}%<extra>%{x}</extra>` })),
    { barmode: "stack", showlegend: true, legend: { y: -0.12, yanchor: "top" }, yaxis: { range: [0, 100], ticksuffix: "%" }, margin: { b: 80 } });
  };
  veQuy();
  document.getElementById("kp-theo").onclick = e => { const b = e.target.closest("[data-v]"); if (!b) return; S.kp.kb_theo = b.dataset.v;
    document.querySelectorAll("#kp-theo button").forEach(x => x.setAttribute("aria-pressed", x.dataset.v === S.kp.kb_theo)); veQuy(); };
  // hồ sơ cụm
  const tc = Object.keys(B);
  const thanh = (v, m = 1) => `<div class="thanh-trong-o"><div class="t" style="width:${(v / m * 100).toFixed(1)}%"></div><span>${pt(v, 0)}</span></div>`;
  document.getElementById("kp-cum-bang").innerHTML = bangHTML(["Cụm", "Số chuỗi", "% chuỗi", "% doanh thu 52 tuần", "% doanh thu kiểm tra", "ADI", "CV²", "% tuần 0", "% DT quý 4", "Giá trung vị"],
    tc.map(t => { const b = B[t], m = b.median; return [`<b style="white-space:nowrap">${esc(t)}</b>`, so(b.n_series), thanh(b.share_series, 0.5), thanh(b.share_revenue_last52), thanh(b.share_test_revenue), so(m.adi, 2), so(m.cv2, 2), pt(m.zero_share, 0), pt(m.q4_share, 0), so(m.price_median, 1)]; }),
    { so_cot: [1, 5, 6, 7, 8, 9] });
  S.csv["kp-cum"] = () => ["ho_so_cum.csv", ["cum", "so_chuoi", "ty_le_chuoi", "ty_le_dt_52_tuan", "ty_le_dt_kiem_tra", "adi", "cv2", "ty_le_tuan_0", "ty_le_dt_q4", "gia_trung_vi"],
    tc.map(t => { const b = B[t], m = b.median; return [t, b.n_series, b.share_series, b.share_revenue_last52, b.share_test_revenue, m.adi, m.cv2, m.zero_share, m.q4_share, m.price_median]; })];
  const ks = cum.k_selection;
  ve("kp-k", [
    { x: ks.map(r => r.k), y: ks.map(r => r.kmeans_silhouette), mode: "lines+markers", line: { color: MAU.nhan, width: 2.2 }, hovertemplate: "k=%{x}: %{y:.3f}<extra>Silhouette K-means</extra>" },
    { x: ks.map(r => r.k), y: ks.map(r => r.ward_silhouette), mode: "lines+markers", line: { color: MAU.xam, dash: "dot" }, hovertemplate: "k=%{x}: %{y:.3f}<extra>Silhouette Ward</extra>" },
    { x: ks.map(r => r.k), y: ks.map(r => r.kmeans_davies_bouldin), mode: "lines+markers", yaxis: "y2", line: { color: MAU.chuNhat, width: 1.4 }, hovertemplate: "k=%{x}: %{y:.2f}<extra>Davies–Bouldin K-means</extra>" },
  ], { xaxis: { dtick: 1, title: { text: "Số cụm k", font: { size: 11 } } }, yaxis: { title: { text: "Silhouette", font: { size: 11 } } },
    yaxis2: { overlaying: "y", side: "right", title: { text: "Davies–Bouldin", font: { size: 11 } }, showgrid: false, tickfont: { color: MAU.chuNhat } },
    shapes: [{ type: "rect", x0: cum.final_k - 0.3, x1: cum.final_k + 0.3, yref: "paper", y0: 0, y1: 1, fillcolor: MAU.nhanNhat, line: { width: 0 } }],
    annotations: [{ x: cum.final_k, yref: "paper", y: 1, text: "chọn", showarrow: false, font: { color: MAU.nhan, size: 11 }, yshift: 6 },
      { x: ks[ks.length - 1].k, y: ks[ks.length - 1].kmeans_silhouette, text: "Silhouette K-means", xanchor: "right", yshift: 12, showarrow: false, font: { color: MAU.nhan, size: 10.5 } },
      { x: ks[ks.length - 1].k, y: ks[ks.length - 1].kmeans_davies_bouldin, yref: "y2", text: "Davies–Bouldin", xanchor: "right", yshift: -12, showarrow: false, font: { color: MAU.chuNhat, size: 10.5 } }], margin: { r: 56 } });
  const cA = Object.keys(cum.crosstab_A_vs_B_origin1), cB = Object.keys(cum.crosstab_A_vs_B_origin1[cA[0]]);
  const z = cA.map(a => cB.map(b => cum.crosstab_A_vs_B_origin1[a][b]));
  ve("kp-cheo", [{ type: "heatmap", z, x: cB.map(b => b.split(" ")[0]), y: cA.map(a => TEN_NHOM[a] || a), colorscale: [[0, "#ffffff"], [1, MAU.nhan]], showscale: false,
    text: z.map(r => r.map(v => so(v))), texttemplate: "%{text}", textfont: { size: 12 }, customdata: cA.map(() => cB), hovertemplate: "%{y} × %{customdata}: %{z} chuỗi<extra></extra>", xgap: 2, ygap: 2 }],
  { yaxis: { autorange: "reversed" }, margin: { l: 140 } });
  document.getElementById("kp-nl").innerHTML = bangHTML(["Luật", "Nội dung", "Vi phạm", "Tổng kiểm tra", "Tỷ lệ"],
    d.ngoai_lai.map(r => [r.ma_luat, esc(r.luat), so(r.vi_pham), so(r.tong_kiem_tra), pt(r.ty_le_vi_pham, 2)]), { so_cot: [2, 3, 4] });
  document.getElementById("kp-hanh-dong").innerHTML = bangHTML(["Phát hiện", "Hành động", "Chỉ số theo dõi", "Giới hạn"], [
    [`Cụm B1 "chủ lực bán đều": ${pt(B[tc[0]].share_series, 0)} chuỗi nhưng ${pt(B[tc[0]].share_revenue_last52, 0)} doanh thu`, "Ưu tiên kiểm hàng và đối chiếu dự báo hằng tuần cho nhóm này", "Doanh thu dự kiến quý tới; VN1 nhóm Bán đều", "Cụm tính ở một mốc; thành viên đổi ~10%/quý"],
    [`Nhóm bán thưa (Lâu lâu mới bán, Thưa và thất thường) chiếm ${pt(A.intermittent.share_series + A.lumpy.share_series, 0)} chuỗi nhưng ~${pt(A.intermittent.share_revenue_last52 + A.lumpy.share_revenue_last52, 0)} doanh thu`, "Giữ ít hàng, đặt bổ sung khi có đơn; trộn TSB vào dự báo", "Mức phục vụ 90%; điểm VN1 nhóm thưa", "VN1 nhóm này cao (≈ 80), khó cải thiện thêm"],
    ["Sản phẩm mới chiếm phần lớn doanh thu kiểm tra nhưng chưa đủ lịch sử để phân nhóm", "Đặt theo mức cao (P90) và rà soát thủ công", "Tỷ trọng doanh thu sản phẩm mới; Bias% nhóm mới", "Mô hình đang dự báo thấp hơn thực tế cho nhóm này"],
    [`Mùa vụ cuối năm: ${so(cum.flags_by_origin["4"].q4_seasonal)} chuỗi có ≥ 40% doanh thu ở quý 4`, "Không coi đỉnh tuần 47–51 là ngoại lai; thêm đặc trưng mùa vụ", "Bias% quý 4", "Chỉ có 2 năm lịch sử cho mùa vụ"],
  ]);
};

/* ================================================================ 5. CHẤT LƯỢNG DỮ LIỆU */
VE_TAB["chat-luong"] = async p => {
  const d = await tai("chat_luong");
  const kc = d.khia_canh || [], pb = S.cl.pb;
  const diem = (pb_, m) => d.tong && d.tong[pb_] && d.tong[pb_][m] ? d.tong[pb_][m].dat / d.tong[pb_][m].tong : null;
  const trang_thai = v => v === null ? ["xam", "–"] : v >= 0.99 ? ["tot", "Đạt"] : v >= 0.95 ? ["canh", "Cảnh báo"] : ["xau", "Lỗi"];
  const thap = kc.map(k => [k, diem("Sạch", k.ma_khia_canh)]).sort((a, b) => a[1] - b[1])[0];
  p.innerHTML = `
    <h2>Sau làm sạch, ${kc.filter(k => diem("Sạch", k.ma_khia_canh) >= 0.99).length}/${kc.length} khía cạnh đạt ≥ 0,99; thấp nhất là "${esc(thap ? thap[0].khia_canh : "")}" (${so(thap ? thap[1] : null, 4)})</h2>
    <p class="phu-de">"Chính xác" thấp vì đoạn số liệu phẳng/lặp của NBH 00 được giữ và gắn cờ thay vì xoá · 6 khía cạnh DAMA đo trên từng ô (chuỗi × tuần) · Thô = 5 tệp CSV gốc; Sạch = vn1_long.parquet · Đạt ≥ 0,99 · Cảnh báo 0,95–0,99 · Lỗi &lt; 0,95</p>
    <div class="luoi">
      ${kc.map(k => { const s = diem("Sạch", k.ma_khia_canh), t = diem("Thô", k.ma_khia_canh), [l, c] = trang_thai(s);
        return `<div class="the kpi" style="grid-column:span 2" title="${esc(k.quy_tac)}"><div class="nhan">${esc(k.khia_canh)} <span style="color:var(--chu-mo)">· ${esc(k.ten_tieng_anh)}</span></div>
          <div class="kpi-so" style="font-size:24px">${so(s, 4)}</div><div class="boi-canh">${huyHieu(l, c)} thô ${so(t, 4)} ${s !== null && t !== null && Math.abs(s - t) > 1e-6 ? muiTen(s - t, true, 2) : ""}</div></div>`; }).join("")}
      <div class="the c8"><div class="the-dau"><div class="tt"><h3>Điểm từng khía cạnh theo tuần</h3><div class="phu-the">Xanh: sạch · xám: thô · nét đứt: ngưỡng 0,99 và 0,95</div></div>
        <div class="the-cong-cu"><button class="nut nho" data-csv="cl-tuan">CSV</button></div></div><div class="nho-nhieu" id="cl-nho"></div><div class="nguon-the">Nguồn: fact_cldl (scripts/13_du_lieu_bi.py)</div></div>
      ${the({ id: "cl-nbh", lop: "c4", tieu_de: "Điểm theo nhà bán hàng × khía cạnh", phu: "Màu đậm hơn = điểm thấp hơn · chỉ hiện các NBH có ít nhất một khía cạnh < 0,999",
        nguon: "fact_cldl", cao: 470, cong_cu: `<div class="chuyen" id="cl-pb"><button aria-pressed="${pb === "Sạch"}" data-v="Sạch">Sạch</button><button aria-pressed="${pb === "Thô"}" data-v="Thô">Thô</button></div>` })}
      <div class="the c6"><div class="the-dau"><div class="tt"><h3>Trước và sau làm sạch (báo cáo notebook 04)</h3><div class="phu-the">Theo ô và theo chuỗi · số lỗi</div></div></div><div id="cl-ts"></div></div>
      <div class="the c6"><div class="the-dau"><div class="tt"><h3>Lược đồ hình sao của vùng Gold</h3><div class="phu-the">3 bảng sự kiện dùng chung chiều thời gian và nhà bán hàng (conformed dimension)</div></div></div><div id="cl-sao"></div></div>
      <div class="the c12"><div class="the-dau"><div class="tt"><h3>14 luật kiểm tra trên toàn bộ dữ liệu</h3><div class="phu-the">Thanh = tỷ lệ vi phạm (so với luật vi phạm nhiều nhất)</div></div><div class="the-cong-cu"><button class="nut nho" data-csv="cl-luat">CSV</button></div></div><div id="cl-luat"></div></div>
    </div>`;
  // nhỏ nhiều
  if (d.diem) {
    document.getElementById("cl-nho").innerHTML = kc.map(k => `<div class="o"><div class="t">${esc(k.khia_canh)}</div><div id="cl-o-${k.ma_khia_canh}" style="height:150px"></div></div>`).join("");
    kc.forEach(k => {
      const s = d.diem["Sạch"][k.ma_khia_canh] || [], t = d.diem["Thô"][k.ma_khia_canh] || [];
      const all = s.concat(t).filter(v => v !== null), mn = Math.min(0.94, ...all);
      ve(`cl-o-${k.ma_khia_canh}`, [
        { x: d.tuan, y: t, mode: "lines", line: { color: MAU.xam, width: 1.2 }, hovertemplate: "%{x|%d/%m/%Y}: %{y:.4f}<extra>Thô</extra>" },
        { x: d.tuan, y: s, mode: "lines", line: { color: MAU.nhan, width: 1.6 }, hovertemplate: "%{x|%d/%m/%Y}: %{y:.4f}<extra>Sạch</extra>" },
      ], { margin: { l: 40, r: 6, t: 4, b: 24 }, xaxis: { type: "date", tickformat: "%Y", nticks: 4 }, yaxis: { range: [mn - 0.005, 1.003], tickformat: ".2f", nticks: 4 },
        shapes: [0.99, 0.95].map(y => ({ type: "line", y0: y, y1: y, xref: "paper", x0: 0, x1: 1, line: { color: y === 0.99 ? MAU.tot : MAU.xau, width: 0.8, dash: "dot" } })) });
    });
    S.csv["cl-tuan"] = () => ["cldl_theo_tuan.csv", ["tuan", ...kc.flatMap(k => [k.ma_khia_canh + "_sach", k.ma_khia_canh + "_tho"])],
      d.tuan.map((w, i) => [w, ...kc.flatMap(k => [(d.diem["Sạch"][k.ma_khia_canh] || [])[i], (d.diem["Thô"][k.ma_khia_canh] || [])[i]])])];
  } else document.getElementById("cl-nho").innerHTML = `<div class="trong">Chưa có fact_cldl.</div>`;
  const veNBH = () => {
    if (!d.theo_nbh) return;
    const tn = d.theo_nbh[S.cl.pb], nbhs = Object.keys(d.nbh).filter(n => kc.some(k => tn[k.ma_khia_canh] && tn[k.ma_khia_canh][n] !== undefined && tn[k.ma_khia_canh][n] < 0.999));
    const z = nbhs.map(n => kc.map(k => tn[k.ma_khia_canh] ? tn[k.ma_khia_canh][n] ?? null : null));
    ve("cl-nbh", [{ type: "heatmap", z, x: kc.map(k => k.khia_canh.replace(" (ước lượng)", "")), y: nbhs.map(n => d.nbh[n]), zmin: 0.9, zmax: 1, colorscale: [[0, MAU.nhan], [0.9, "#e6eefc"], [1, "#ffffff"]], showscale: false,
      text: z.map(r => r.map(v => v === null ? "" : so(v, 3))), texttemplate: "%{text}", textfont: { size: 10.5 }, xgap: 2, ygap: 2, hovertemplate: "%{y} · %{x}: %{z:.4f}<extra></extra>" }],
    { yaxis: { autorange: "reversed" }, xaxis: { side: "top" }, margin: { l: 60, t: 30 } });
  };
  veNBH();
  document.getElementById("cl-pb").onclick = e => { const b = e.target.closest("[data-v]"); if (!b) return; S.cl.pb = b.dataset.v;
    document.querySelectorAll("#cl-pb button").forEach(x => x.setAttribute("aria-pressed", x.dataset.v === S.cl.pb)); veNBH(); };
  const ts = d.truoc_sau;
  document.getElementById("cl-ts").innerHTML = bangHTML(["Khía cạnh", "Trước (ô)", "Sau (ô)", "Trước (chuỗi)", "Sau (chuỗi)", "Lỗi trước", "Lỗi sau"],
    ts.dong.map(r => [esc(r[0]), so(r[1], 4), `<b>${so(r[2], 4)}</b>`, so(r[3], 4), so(r[4], 4), so(r[5]), so(r[6])]), { so_cot: [1, 2, 3, 4, 5, 6] });
  const sao = d.sao || {}, bs = (t, fact = false) => sao[t] ? `<div class="bang-sao ${fact ? "fact" : ""}"><b>${t}</b><span>${so(sao[t].so_dong)} dòng · ${sao[t].cot.length} cột</span></div>` : "";
  document.getElementById("cl-sao").innerHTML = `<div class="sao"><div class="cot-sao">${bs("dim_thoi_gian")}${bs("dim_nha_ban_hang")}${bs("dim_kho")}</div>
    <div class="cot-sao">${bs("fact_doanh_thu", true)}${bs("fact_du_bao", true)}${bs("fact_cldl", true)}</div>
    <div class="cot-sao">${bs("dim_san_pham")}${bs("dim_kieu_ban")}${bs("dim_khia_canh")}</div></div>
    <p style="font-size:12px;color:var(--chu-nhat);margin:10px 0 0">Hạt fact_doanh_thu: 1 chuỗi × 1 tuần. Bronze = 5 CSV gốc · Silver = vn1_long.parquet · Gold = các bảng trên (parquet), đọc bởi dashboard này và Power BI.</p>`;
  const mx = Math.max(...d.luat.map(r => r.ty_le_vi_pham || 0), 1e-9);
  document.getElementById("cl-luat").innerHTML = bangHTML(["Luật", "Nội dung", "Nhóm", "Vi phạm", "Tổng kiểm tra", "Tỷ lệ", "Ghi chú"],
    d.luat.map(r => [r.ma_luat, esc(r.luat), esc(r.nhom), so(r.vi_pham), so(r.tong_kiem_tra), `<div class="thanh-trong-o"><div class="t" style="width:${((r.ty_le_vi_pham || 0) / mx * 100).toFixed(1)}%"></div><span>${pt(r.ty_le_vi_pham, 2)}</span></div>`, esc(r.ghi_chu)]), { so_cot: [3, 4, 5] });
  S.csv["cl-luat"] = () => ["luat_cldl.csv", ["ma_luat", "luat", "nhom", "vi_pham", "tong_kiem_tra", "ty_le_vi_pham", "ghi_chu"], d.luat.map(r => [r.ma_luat, r.luat, r.nhom, r.vi_pham, r.tong_kiem_tra, r.ty_le_vi_pham, r.ghi_chu])];
};

/* ================================================================ 6. GIÁM SÁT MÔ HÌNH */
VE_TAB["giam-sat"] = async p => {
  const d = await tai("giam_sat"), kh = d.kieu_hong.filter(r => !r.tham_chieu);
  if (!kh.length) { p.innerHTML = `<div class="the trong">Chưa có bảng giam_sat_kieu_hong.</div>`; return; }
  const moc = [...new Set(kh.map(r => r.thu_tu_moc))].sort((a, b) => a - b), cuoi = kh.filter(r => r.thu_tu_moc === moc[moc.length - 1]);
  const ten_moc = Object.fromEntries(kh.map(r => [r.thu_tu_moc, r.ten_moc]));
  const chi_so = [...new Set(kh.map(r => r.chi_so))];
  const psi = ["PSI doanh thu tuần (ô có bán)", "PSI giá (ô có bán)"];
  const max_psi = Math.max(...kh.filter(r => psi.includes(r.chi_so)).map(r => r.gia_tri));
  const tg = kh.filter(r => r.chi_so.startsWith("Tỷ lệ ô có bán thiếu giá")).sort((a, b) => a.thu_tu_moc - b.thu_tu_moc);
  S.gs_tieu_de_gia = tg.length ? `Tỷ lệ tuần có bán bị thiếu giá: ${pt(tg[0].gia_tri, 2)} → ${pt(tg[tg.length - 1].gia_tri, 2)}${tg[tg.length - 1].dat ? "" : ", đã vượt ngưỡng 1%"}` : "Tỷ lệ thiếu giá";
  const F = ["F1", "F2", "F3", "F4"], TEN = { F1: "Rò rỉ thông tin tương lai", F2: "Thiếu dữ liệu", F3: "Dữ liệu trôi theo thời gian", F4: "Giá trị mục tiêu bị nhiễu" };
  p.innerHTML = `
    <h2>Chưa cần huấn luyện lại: PSI cao nhất ${so(max_psi, 3)}, thấp xa ngưỡng 0,25</h2>
    <p class="phu-de">Bốn kiểu hỏng (failure modes) kiểm ở đầu mỗi quý, chỉ từ dữ liệu trước mốc · ${moc.length} mốc từ ${ten_moc[moc[0]]} đến ${ten_moc[moc[moc.length - 1]]} · quy tắc: PSI &gt; 0,25 → huấn luyện lại</p>
    <div class="luoi">
      ${F.map(f => { const x = cuoi.filter(r => r.ma_kieu_hong === f), loi = x.filter(r => !r.dat);
        return kpi({ nhan: `${f} · ${TEN[f]}`, so_lon: loi.length ? huyHieu("canh", `${loi.length} vượt ngưỡng`) : huyHieu("tot", "Đạt"),
          boi_canh: x.map(r => `${esc(r.chi_so)}: <b>${so(r.gia_tri, 3)}</b> (${esc(r.dieu_kien)})`).join("<br>"), tooltip: x[0] ? x[0].hanh_dong : "" }); }).join("")}
      ${the({ id: "gs-psi", lop: "c6", tieu_de: `Độ trôi dữ liệu (PSI) qua các mốc: cao nhất ${so(max_psi, 3)}`, phu: "PSI so phân phối 13 tuần trước mốc với 52 tuần trước đó · đỏ: ngưỡng huấn luyện lại 0,25 · cam: theo dõi 0,10", nguon: "giam_sat_kieu_hong", cao: 300 })}
      ${the({ id: "gs-khac", lop: "c6", tieu_de: S.gs_tieu_de_gia, phu: "Tỷ lệ ô có bán thiếu giá hợp lệ, 13 tuần trước mốc · nét đứt: ngưỡng 1%", nguon: "giam_sat_kieu_hong", cao: 300 })}
      <div class="the c12"><div class="the-dau"><div class="tt"><h3>Bảng giám sát đầy đủ: chỉ số × mốc</h3><div class="phu-the">Ô cam = vượt ngưỡng · cột cuối: hành động khi vượt</div></div><div class="the-cong-cu"><button class="nut nho" data-csv="gs-bang">CSV</button></div></div><div id="gs-bang"></div></div>
      ${d.acctempo ? the({ id: "gs-acc", lop: "c12", tieu_de: "AccTEMPO: hiệu năng × sức khoẻ dữ liệu của từng cấu hình", phu: "Trục ngang: S_san (sức khoẻ) · trục dọc: S_perf (hiệu năng) · đường chia góc phần tư x0 = 0,75, y0 = hiệu năng naive xác thực", nguon: "acctempo", cao: 380 })
        : `<div class="the c12"><div class="trong">AccTEMPO cần dự báo riêng của GBM và Chronos-2 (có trong gói demo của nhóm); bộ xem trước không có bảng này.</div></div>`}
    </div>`;
  const xm = moc.map(m => ten_moc[m]);
  ve("gs-psi", [
    ...psi.map((c, i) => ({ x: xm, y: moc.map(m => (kh.find(r => r.thu_tu_moc === m && r.chi_so === c) || {}).gia_tri), mode: "lines+markers", name: c,
      line: { color: i ? MAU.xam : MAU.nhan, width: 2 }, hovertemplate: `%{x}: %{y:.4f}<extra>${c}</extra>` })),
  ], { yaxis: { range: [0, 0.28], title: { text: "PSI", font: { size: 11 } } }, xaxis: { type: "category" },
    shapes: [{ type: "line", y0: 0.25, y1: 0.25, xref: "paper", x0: 0, x1: 1, line: { color: MAU.xau, dash: "dash", width: 1.2 } }, { type: "line", y0: 0.1, y1: 0.1, xref: "paper", x0: 0, x1: 1, line: { color: MAU.canh, dash: "dot", width: 1 } }],
    annotations: [{ xref: "paper", x: 1, y: 0.25, text: "huấn luyện lại", xanchor: "right", yshift: 9, showarrow: false, font: { color: MAU.xau, size: 11 } },
      { xref: "paper", x: 1, y: 0.1, text: "theo dõi", xanchor: "right", yshift: 9, showarrow: false, font: { color: MAU.canh, size: 11 } },
      { x: xm[xm.length - 1], y: (kh.find(r => r.thu_tu_moc === moc[moc.length - 1] && r.chi_so === psi[0]) || {}).gia_tri, text: "doanh thu", xanchor: "left", xshift: 6, showarrow: false, font: { color: MAU.nhan, size: 11 } },
      { x: xm[xm.length - 1], y: (kh.find(r => r.thu_tu_moc === moc[moc.length - 1] && r.chi_so === psi[1]) || {}).gia_tri, text: "giá", xanchor: "left", xshift: 6, yshift: 8, showarrow: false, font: { color: MAU.chuNhat, size: 11 } }], margin: { r: 60 } });
  const cs = "Tỷ lệ ô có bán thiếu giá hợp lệ, 13 tuần trước mốc";
  const yv = moc.map(m => (kh.find(r => r.thu_tu_moc === m && r.chi_so === cs) || {}).gia_tri);
  ve("gs-khac", [{ x: xm, y: yv.map(v => v * 100), type: "bar", marker: { color: yv.map(v => v > 0.01 ? MAU.canh : MAU.xamNhat) }, text: yv.map(v => pt(v, 2)), textposition: "outside", textfont: { size: 11 }, hovertemplate: "%{x}: %{y:.2f}%<extra></extra>" }],
  { yaxis: { rangemode: "tozero", ticksuffix: "%", range: [0, Math.max(1.3, ...yv.map(v => v * 100 * 1.2))] }, xaxis: { type: "category" },
    shapes: [{ type: "line", y0: 1, y1: 1, xref: "paper", x0: 0, x1: 1, line: { color: MAU.chuNhat, dash: "dash", width: 1 } }] });
  const hd = Object.fromEntries(kh.map(r => [r.chi_so, [r.kieu_hong, r.dieu_kien, r.hanh_dong]]));
  document.getElementById("gs-bang").innerHTML = `<div class="bang-wrap"><table class="bang"><thead><tr><th>Kiểu hỏng</th><th>Chỉ số</th><th>Ngưỡng</th>${xm.map(x => `<th class="so">${x}</th>`).join("")}<th>Hành động khi vượt</th></tr></thead><tbody>
    ${chi_so.map(c => `<tr><td>${esc(hd[c][0])}</td><td>${esc(c)}</td><td>${esc(hd[c][1])}</td>${moc.map(m => { const r = kh.find(x => x.thu_tu_moc === m && x.chi_so === c);
      return r ? `<td class="so" style="${r.dat ? "" : "background:var(--canh-nen);color:var(--canh);font-weight:600"}" title="${esc(r.chi_tiet)}">${r.dat ? "" : "! "}${so(r.gia_tri, r.gia_tri >= 10 ? 0 : 3)}</td>` : "<td></td>"; }).join("")}<td>${esc(hd[c][2])}</td></tr>`).join("")}</tbody></table></div>`;
  S.csv["gs-bang"] = () => ["giam_sat_kieu_hong.csv", ["kieu_hong", "chi_so", "moc", "gia_tri", "nguong", "dat", "hanh_dong"], kh.map(r => [r.kieu_hong, r.chi_tiet, r.ten_moc, r.gia_tri, r.dieu_kien, r.dat, r.hanh_dong])];
  if (d.acctempo) {
    const a = d.acctempo, mh = [...new Set(a.map(r => r.mo_hinh))], mau = { Naive: MAU.xam, GBM: MAU.nhan, "Chronos-2": "#0f8b8d" };
    ve("gs-acc", mh.map(m => { const x = a.filter(r => r.mo_hinh === m); return { x: x.map(r => r.ssan), y: x.map(r => r.sperf), mode: "markers", name: m, text: x.map(r => r.cau_hinh),
      marker: { color: mau[m] || MAU.chuNhat, size: 9, symbol: x.map(r => r.tap.includes("2023") ? "circle" : "circle-open") }, hovertemplate: "%{text}<br>S_san %{x:.3f} · S_perf %{y:.3f}<extra></extra>" }; }),
    { showlegend: true, xaxis: { title: { text: "S_san (sức khoẻ dữ liệu/dự báo)", font: { size: 11 } } }, yaxis: { title: { text: "S_perf (hiệu năng)", font: { size: 11 } } },
      shapes: [{ type: "line", x0: a[0].x0, x1: a[0].x0, yref: "paper", y0: 0, y1: 1, line: { color: MAU.chuNhat, dash: "dash", width: 1 } }, { type: "line", y0: a[0].y0, y1: a[0].y0, xref: "paper", x0: 0, x1: 1, line: { color: MAU.chuNhat, dash: "dash", width: 1 } }] });
  }
};

/* ================================================================ 7. PHƯƠNG PHÁP */
VE_TAB["phuong-phap"] = async p => {
  const m = S.d.meta, dg = (await tai("du_bao")).danh_gia.find(r => r.thu_tu_ky === 5) || {}, tt = S.d.du_bao.thong_tin;
  const ts = S.d.du_bao.trong_so;
  p.innerHTML = `
    <h2>Phương pháp, định nghĩa KPI và cách tái lập</h2>
    <p class="phu-de">Phần này dành cho người cần kiểm tra con số: mỗi mục mở ra khi bấm.</p>
    <details class="acc" open><summary>Luồng BI 5 thành phần của lần chạy này</summary><div class="noi-dung">
      <p>Thu thập (5 tệp CSV gốc) → Lưu trữ (Bronze: CSV · Silver: <code>vn1_long.parquet</code> · Gold: bảng sự kiện và chiều dạng parquet) → Xử lý (làm sạch, đặc trưng giống lúc huấn luyện) → Phân tích (mô hình đã lưu, đánh giá, quyết định) → Trực quan (dashboard này).</p>
      ${bangHTML(["#", "Bước", "Giây", "Ghi chú"], m.nhat_ky.map(r => [r.thu_tu, esc(r.buoc), so(r.giay, 1), esc(r.ghi_chu)]), { so_cot: [2] })}
      <p>Tổng thời gian: <b>${so(m.tong_giay, 1)} giây</b> ${m.dat_3_phut ? huyHieu("tot", "dưới 3 phút") : huyHieu("xau", "quá 3 phút")} · lúc ${esc(m.thoi_diem_chay)} · mô hình: ${esc(m.mo_hinh)}</p>
      <p>Dữ liệu dashboard tạo lúc ${esc(m.tao_luc)} từ <code>${esc(m.thu_muc_gold)}</code>.</p></div></details>
    <details class="acc"><summary>Định nghĩa KPI: công thức, mục tiêu, tần suất</summary><div class="noi-dung">
      ${bangHTML(["KPI", "Công thức", "Mục tiêu", "Tần suất", "Người dùng"], [
        ["Doanh thu dự kiến quý tới", "Σ dự báo 13 tuần của mọi chuỗi; khoảng 80% = f ± 1,28·√(Σ phương sai + (c·f)²)", "≥ cùng kỳ năm trước", "Đầu mỗi quý", "Mua hàng, kế hoạch"],
        ["Tăng trưởng doanh thu cùng kỳ", "Doanh thu năm (quý) / cùng kỳ năm trước − 1", "≥ +10%", "Quý", "Quản lý"],
        ["Tỷ trọng doanh thu sản phẩm mới", "Doanh thu chuỗi có < 26 tuần lịch sử / tổng doanh thu", "≥ 10%", "Quý", "Quản lý ngành hàng"],
        ["Tỷ lệ chuỗi ngừng bán", "Chuỗi 26 tuần liền không bán / chuỗi đang có, trung bình 4 quý", "≤ 15%", "Quý", "Quản lý ngành hàng"],
        ["Sai số dự báo VN1", "Mỗi quý: MAE% + |Bias%| = (Σ|f − a| + |Σ(f − a)|) / Σa; trung bình 4 quý", `< naive (${so(dg.vn1_naive, 2)})`, "Mỗi quý khi có số thật", "Nhóm dữ liệu"],
        ["Độ phủ khoảng 80%", "Tỷ lệ ô (chuỗi, tuần) có thực tế nằm trong [P10, P90]", "75–90%", "Mỗi quý", "Nhóm dữ liệu"]])}
      <p>Mục tiêu kinh doanh do nhóm đặt để minh hoạ cách đọc dashboard; doanh nghiệp thay bằng kế hoạch thật.</p></div></details>
    <details class="acc"><summary>Bài toán, cách chia dữ liệu và mô hình cuối</summary><div class="noi-dung">
      <ul><li>Dự báo doanh thu 13 tuần cho ${so(m.so_chuoi)} chuỗi (${m.so_nbh} nhà bán hàng, ${so(m.so_kho)} kho, ${so(m.so_san_pham)} sản phẩm), dữ liệu tuần từ ${ngay(m.tuan_dau)} đến ${ngay(m.tuan_cuoi)}.</li>
      <li>Mốc trượt, chỉ dùng dữ liệu trước mốc. Xác thực (chọn mô hình, học trọng số): 10/01, 11/04, 11/07, 10/10/2022. Kiểm tra (chấm một lần): 09/01, 10/04, 10/07, 09/10/2023. Quý tới: từ ${ngay(m.quy_toi_tu)}.</li>
      <li>Mô hình cuối: <b>trộn theo nhóm</b>. Mỗi nhóm Syntetos–Boylan có bộ trọng số riêng cho GBM (HistGradientBoosting, Poisson, ${tt.dac_trung.length} đặc trưng), Chronos-2 zero-shot, naive và TSB. Trọng số: ${Object.entries(ts.theo_nhom).map(([k, v]) => `${TEN_NHOM[k] || k} = ${Object.entries(v).map(([a, b]) => `${so(b * 100, 0)}% ${TEN_TP[a] || a}`).join(" + ")}`).join("; ")}.</li>
      <li>Khoảng 80%: hai mô hình phân vị GBM (P10, P90) giữ độ rộng quanh dự báo trộn.</li>
      <li>Đề xuất nhập = (dự kiến + a × (P90 − dự kiến)) / giá gần nhất, làm tròn lên; a chọn nhỏ nhất để 4 quý 2023 đủ hàng cho ≥ 90% doanh thu.</li></ul></div></details>
    <details class="acc"><summary>Vì sao có hai con số 52,14 và 52,54?</summary><div class="noi-dung">
      <p>52,54 (57,85) là ô <b>V2 × Trộn</b> trong bảng thực nghiệm (tiền xử lý V2 của nhóm, chấm bằng bộ chấm chung). 52,14 là bản trộn của gói demo (so sánh công bằng: lịch sử giữ từ tuần bán đầu tiên, Chronos-2 chạy lại, sklearn 1.8.0). Cả hai cùng thắng naive 65,38 và hai mô hình SOTA. Dashboard hiện số của lần chạy mô hình gần nhất; bảng thực nghiệm giữ số đã khoá.</p></div></details>
    <details class="acc"><summary>Giới hạn và kiểu hỏng cần biết khi dùng</summary><div class="noi-dung"><ul>
      <li>VN1 không có dữ liệu tồn kho, nên "đề xuất có cho quý tới" chưa trừ hàng còn trong kho.</li>
      <li>Sản phẩm mới và nhóm bán thưa có sai số cao (VN1 ≈ 80+); nhóm mới bị dự báo thấp hơn thực tế. Nên rà soát thủ công.</li>
      <li>1% chuỗi gây khoảng 1/3 tổng sai số: kiểm tra tay nhóm này có lợi nhất.</li>
      <li>Số liệu phẳng của NBH 00 (trước 29/08/2022) được giữ và gắn cờ, không chấm điểm.</li>
      <li>Giám sát: PSI &gt; 0,25 → huấn luyện lại; thiếu giá &gt; 1% → báo nguồn dữ liệu; rò rỉ (AUC cờ giá trống &gt; 0,95) → loại đặc trưng.</li></ul></div></details>
    <details class="acc"><summary>Tái lập và chạy demo</summary><div class="noi-dung"><ol>
      <li>Giải nén gói demo của nhóm (có <code>scripts/</code>, <code>mo_hinh/</code>, <code>raw/</code>, <code>bi_giam_sat/du_lieu</code>), giữ scikit-learn 1.8.0.</li>
      <li><code>python server.py --vn1 &lt;thư mục gói&gt;</code> rồi mở <code>http://127.0.0.1:8600</code>.</li>
      <li>Bấm <b>▶ Chạy dự báo</b>: dashboard gọi <code>scripts/15_du_bao_demo.py</code> (mô hình đã lưu, không huấn luyện lại, &lt; 3 phút) rồi tự làm mới mọi trang. Hoặc <b>⇪ Tải dữ liệu mới</b>: tải 5 tệp CSV gốc, raw/ cũ được sao lưu.</li>
      <li>Seed cố định (bootstrap seed 0, K-means random_state cố định). Không có khoá, mật khẩu hay dữ liệu cá nhân trong dashboard.</li></ol></div></details>`;
};

/* ---------------------------------------------------------------- chạy dự báo / tải dữ liệu */
const hop = document.getElementById("hop"), hopThan = document.getElementById("hop-than");
document.getElementById("hop-dong").onclick = () => { hop.hidden = true; };
async function trangThai() { const r = await fetch("/api/trang_thai", { cache: "no-store" }); if (!r.ok) throw new Error("server"); return r.json(); }
function veNhatKy(tt) {
  const el = document.getElementById("hop-log"); if (!el) return;
  el.textContent = (tt.tien_trinh.dong || []).map(d => d.replace(/^\[[^\]]*\]\s*/, "")).join("\n") || "…";
  el.scrollTop = el.scrollHeight;
}
async function theoDoi() {
  const tt = await trangThai(); veNhatKy(tt);
  const kq = document.getElementById("hop-kq");
  if (tt.tien_trinh.dang_chay) { kq.innerHTML = `Đang chạy (bắt đầu ${tt.tien_trinh.bat_dau})…`; setTimeout(theoDoi, 1000); return; }
  if (tt.tien_trinh.loi) { kq.innerHTML = huyHieu("xau", "Lỗi: " + tt.tien_trinh.loi); return; }
  kq.innerHTML = huyHieu("tot", tt.tien_trinh.ket_qua || "Xong") + " · đang làm mới dashboard…";
  S.d = {}; S.da_ve = {}; S.dx_dong = null; await khoiDong(false);
  const dg = S.d.tong_quan.danh_gia.find(r => r.thu_tu_ky === 5) || {};
  kq.innerHTML = huyHieu("tot", tt.tien_trinh.ket_qua || "Xong") + ` · VN1 mới: <b>${so(dg.vn1_mo_hinh, 2)}</b> (naive ${so(dg.vn1_naive, 2)}) · dữ liệu đã làm mới`;
}
function khongChayDuoc(tt, lam) {
  hopThan.innerHTML = `<p>${lam} cần <b>gói mô hình của nhóm</b> (<code>scripts/15_du_bao_demo.py</code>, <code>mo_hinh/gbm_*.joblib</code>, <code>mo_hinh/chronos-2</code>), vì dashboard phải dùng mô hình đã huấn luyện chứ không hiện kết quả cố định.</p>
    <p>Hiện dashboard đang ở chế độ <b>${tt.nguon === "xem_truoc" ? "XEM TRƯỚC" : esc(tt.nguon || "?")}</b>. Cách bật:</p>
    <ol><li>Giải nén <code>goi_demo_VN1.zip</code> (ví dụ vào <code>C:\\Users\\Public\\Documents\\UIT\\UIT\\DS317\\VN1</code>).</li>
    <li>Chạy lại <code>python server.py --vn1 &lt;thư mục đó&gt;</code> (hoặc đặt biến môi trường <code>VN1_DIR</code>).</li></ol>`;
}
document.getElementById("nut-chay").onclick = async () => {
  hop.hidden = false; document.getElementById("hop-tieu-de").textContent = "Chạy dự báo bằng mô hình đã huấn luyện";
  let tt; try { tt = await trangThai(); } catch (e) { hopThan.innerHTML = `<p>Không kết nối được server. Hãy mở dashboard bằng <code>python server.py</code>.</p>`; return; }
  if (!tt.vn1_chay_duoc) { khongChayDuoc(tt, "Chạy dự báo"); return; }
  hopThan.innerHTML = `<p>Luồng: nạp 5 CSV gốc → tiền xử lý giống lúc huấn luyện (kiểm dấu vân tay đặc trưng) → GBM đã lưu + Chronos-2 + naive + TSB → trộn theo nhóm → đánh giá 4 quý 2023 → đề xuất nhập hàng → ghi vùng Gold → làm mới dashboard. Mục tiêu dưới 3 phút.</p>
    <p style="font-size:12px;color:var(--chu-nhat)">Thư mục: <code>${esc(tt.vn1_chay_duoc)}</code></p>
    <button class="nut chinh" id="hop-bat-dau">▶ Bắt đầu</button> <span id="hop-kq"></span><div class="nhat-ky" id="hop-log" style="margin-top:10px">…</div>`;
  document.getElementById("hop-bat-dau").onclick = async e => {
    e.target.disabled = true;
    const r = await (await fetch("/api/chay", { method: "POST" })).json();
    document.getElementById("hop-kq").textContent = r.thong_bao; if (r.ok) theoDoi(); else e.target.disabled = false;
  };
};
document.getElementById("nut-tai-len").onclick = async () => {
  hop.hidden = false; document.getElementById("hop-tieu-de").textContent = "Tải dữ liệu mới và dự báo lại";
  let tt; try { tt = await trangThai(); } catch (e) { hopThan.innerHTML = `<p>Không kết nối được server. Hãy mở dashboard bằng <code>python server.py</code>.</p>`; return; }
  if (!tt.vn1_chay_duoc) { khongChayDuoc(tt, "Tải dữ liệu mới"); return; }
  hopThan.innerHTML = `<p>Chọn đủ 5 tệp CSV gốc, đúng tên: ${tt.tep_goc.map(t => `<code>${esc(t)}</code>`).join(", ")}. Ba cột đầu phải là Client, Warehouse, Product; các cột sau là tuần. Thư mục raw/ cũ được sao lưu trước khi ghi đè.</p>
    <input type="file" id="hop-tep" multiple accept=".csv"> <button class="nut chinh" id="hop-gui">⇪ Tải lên và dự báo</button> <span id="hop-kq"></span><div class="nhat-ky" id="hop-log" style="margin-top:10px">…</div>`;
  document.getElementById("hop-gui").onclick = async e => {
    const f = document.getElementById("hop-tep").files; if (!f.length) return;
    const fd = new FormData(); [...f].forEach(x => fd.append("tep", x, x.name));
    e.target.disabled = true; document.getElementById("hop-kq").textContent = "Đang tải lên…";
    const r = await (await fetch("/api/tai_len", { method: "POST", body: fd })).json();
    document.getElementById("hop-kq").textContent = r.thong_bao; if (r.ok) theoDoi(); else e.target.disabled = false;
  };
};

/* ---------------------------------------------------------------- khởi động */
async function khoiDong(lan_dau = true) {
  try { await Promise.all([tai("meta", true), tai("tong_quan", true)]); }
  catch (e) {
    document.querySelector("main").innerHTML = `<div class="the trong">Không đọc được dữ liệu dashboard. Chạy <code>python chuan_bi_du_lieu.py</code> rồi <code>python server.py</code> và mở http://127.0.0.1:8600.<br>${esc(e.message)}</div>`;
    return;
  }
  const m = S.d.meta, sel = document.getElementById("chon-nbh");
  sel.innerHTML = `<option value="tat_ca">Tất cả (${m.so_nbh})</option>` + S.d.tong_quan.nbh.slice().sort((a, b) => a.ma_nha_ban_hang - b.ma_nha_ban_hang)
    .map(n => `<option value="${n.ma_nha_ban_hang}">${esc(n.nha_ban_hang)} · ${esc(n.quy_mo)}</option>`).join("");
  if (![...sel.options].some(o => o.value === S.nbh)) S.nbh = "tat_ca";
  sel.value = S.nbh;
  const chip = document.getElementById("chip-nguon"), xt = m.nguon === "xem_truoc";
  chip.textContent = xt ? "XEM TRƯỚC" : "Gói demo (mô hình thật)"; chip.className = "chip nguon " + (xt ? "xem-truoc" : "that");
  chip.title = m.mo_hinh;
  const bxt = document.getElementById("bang-xem-truoc");
  bxt.hidden = !xt;
  bxt.innerHTML = xt ? `<b>Chế độ xem trước.</b> Chưa có gói mô hình của nhóm (goi_demo_VN1), nên: số 2023 là dự báo thật của mô hình V2 × Trộn (52,54); <b>quý tới tạm dùng dự báo đơn giản (½ trung bình 13 tuần + ½ cùng kỳ năm trước)</b>, chưa phải mô hình của nhóm. Đặt gói demo rồi chạy lại server để dùng mô hình đã huấn luyện.` : "";
  document.getElementById("chan").innerHTML = `Nguồn: vùng Gold <code>${esc(m.thu_muc_gold)}</code> · lần chạy dự báo ${esc(m.thoi_diem_chay)} (${so(m.tong_giay, 0)} giây) · dữ liệu đến tuần ${ngay(m.tuan_cuoi)} · DS317 Nhóm 8`;
  capNhatChip();
  if (lan_dau) {
    sel.onchange = () => { S.nbh = sel.value; capNhatChip(); S.dx.kho = ""; chonTab(S.tab); };
    document.querySelectorAll(".tabs [role=tab]").forEach(b => { b.onclick = () => chonTab(b.dataset.tab); });
    document.querySelector(".tabs").addEventListener("keydown", e => {
      if (!["ArrowRight", "ArrowLeft"].includes(e.key)) return;
      const i = TABS.indexOf(S.tab), j = (i + (e.key === "ArrowRight" ? 1 : -1) + TABS.length) % TABS.length;
      chonTab(TABS[j]); document.getElementById("tab-" + TABS[j]).focus();
    });
    window.addEventListener("hashchange", () => { const t = S.tab, n = S.nbh; docHash(); if (t !== S.tab || n !== S.nbh) { sel.value = S.nbh; capNhatChip(); chonTab(S.tab); } });
  }
  await chonTab(S.tab, true);
}
docHash();
khoiDong();
