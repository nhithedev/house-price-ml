/* Giao diện demo dự đoán giá nhà.
 * - Dropdown tỉnh/quận/phường, danh sách đường theo phường và dự án theo tỉnh lấy từ options.json;
 *   bảng 5 mô hình từ /api/models (hoặc metrics.json tĩnh). Cả hai file tĩnh do `python -m src.make_options` sinh.
 * - Dự đoán: POST /api/predict. Nếu server chưa chạy thì dùng ước tính tạm theo trung vị khu vực
 *   (gắn nhãn rõ) để vẫn xem được giao diện.
 *
 * Hợp đồng API
 *   POST /api/predict  body: {tinh, quan_huyen, phuong_xa, duong, du_an, dien_tich, so_phong_ngu, so_tang, so_phong_tam,
 *                             mat_tien, duong_vao, phap_ly, noi_that, huong_nha, la_du_an, model}  (trường tuỳ chọn có thể null)
 *                      trả về: {gia_m2, model, low, high, tong_gia_ty, tong_low_ty, tong_high_ty, known:{street,project}, factors?:[{name, effect_pct}]}
 *   GET  /api/models   trả về: [{id, name, in_use, train_mae, cv_mae, cv_std, mae, rmse, r2, mape}]
 */
const $ = id => document.getElementById(id);
const API = "/api";
const MIN_N = 10;            // số tin tối thiểu để dùng trung vị của một khu vực làm mốc
const FEW = 100;             // tỉnh có ít hơn số tin này thì cảnh báo
const MODELS = [["xgboost", "XGBoost (mặc định, chính xác nhất)"], ["lightgbm", "LightGBM"], ["rf", "Random Forest (nạp chậm)"],
                ["ridge", "Ridge Regression"], ["median", "Trung vị (mốc tham chiếu)"]];
let OPT;

const fmt = (n, d = 1) => n.toLocaleString("vi-VN", {maximumFractionDigits: d, minimumFractionDigits: d});
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const opt = (v, label = v, sel = false) => `<option value="${esc(v)}"${sel ? " selected" : ""}>${esc(label)}</option>`;
const unknown = `<option value="">Không rõ</option>`;

async function init() {
  OPT = await (await fetch("options.json")).json();
  $("model").innerHTML = MODELS.map(([v, l]) => opt(v, l)).join("");
  $("tinh").innerHTML = Object.entries(OPT.provinces)
    .map(([t, v]) => opt(t, `${t} (${v.count.toLocaleString("vi-VN")} tin)`, t === "Hà Nội")).join("");
  $("phaply").innerHTML = unknown + OPT.legal.map(v => opt(v)).join("");
  $("noithat").innerHTML = unknown + OPT.furniture.map(v => opt(v)).join("");
  $("huong").innerHTML = unknown + OPT.directions.map(v => opt(v)).join("");
  $("pn").innerHTML = unknown + Array.from({length: 9}, (_, i) => i + 1).map(n => opt(n, n, n === 3)).join("");
  $("dt").value = Math.round(OPT.area.median);
  fillDistricts();
  $("tinh").onchange = fillDistricts;
  $("quan").onchange = fillWards;
  $("phuong").onchange = fillStreets;
  $("form").onsubmit = onSubmit;
  loadModels();
}

function fillDistricts() {
  const p = OPT.provinces[$("tinh").value];
  $("quan").innerHTML = Object.entries(p.districts)
    .map(([q, v]) => opt(q, `${q} (${v.count})`)).join("");
  $("dsDuan").innerHTML = Object.entries(p.projects).map(([n, c]) => `<option value="${esc(n)}">${c} tin</option>`).join("");
  $("duanTen").value = "";
  const note = $("tinhNote");
  note.hidden = p.count >= FEW;
  note.textContent = `Tỉnh này chỉ có ${p.count} tin trong dữ liệu huấn luyện, kết quả kém tin cậy.`;
  fillWards();
}

function fillWards() {
  const d = OPT.provinces[$("tinh").value].districts[$("quan").value];
  $("phuong").innerHTML = unknown + Object.entries(d.wards).map(([w, v]) => opt(w, `${w} (${v.count})`)).join("");
  fillStreets();
}

function fillStreets() {
  const w = $("phuong").value && OPT.provinces[$("tinh").value].districts[$("quan").value].wards[$("phuong").value];
  $("duong").value = "";
  $("duong").disabled = !w;
  $("duong").placeholder = w ? "Gõ để tìm (không bắt buộc)" : "Chọn phường trước";
  $("dsDuong").innerHTML = w ? Object.entries(w.streets).map(([n, c]) => `<option value="${esc(n)}">${c} tin</option>`).join("") : "";
}

const num = id => $(id).value === "" ? null : +$(id).value;
const str = id => $(id).value.trim() || null;

function payload() {
  const duAn = str("duanTen");
  return {
    tinh: $("tinh").value, quan_huyen: $("quan").value, phuong_xa: str("phuong"),
    duong: duAn ? null : str("duong"), du_an: duAn,
    dien_tich: num("dt"), so_phong_ngu: num("pn"), so_tang: num("tang"), so_phong_tam: num("pt"),
    mat_tien: num("mt"), duong_vao: num("dv"), phap_ly: str("phaply"), noi_that: str("noithat"),
    huong_nha: str("huong"), la_du_an: (duAn || $("laduan").checked) ? 1 : 0, model: $("model").value,
  };
}

/* Mốc so sánh: phường (đủ tin) -> quận -> tỉnh. */
function baseline(p) {
  const prov = OPT.provinces[p.tinh], d = prov.districts[p.quan_huyen], w = p.phuong_xa && d.wards[p.phuong_xa];
  if (w && w.count >= MIN_N) return {value: w.median, label: p.phuong_xa};
  if (d.count >= MIN_N) return {value: d.median, label: p.quan_huyen};
  return {value: prov.median, label: p.tinh};
}

async function predict(p) {
  let r;
  const offline = () => ({gia_m2: baseline(p).value, model: "Ước tính tạm (trung vị khu vực, chưa có server)"});
  try {
    r = await fetch(`${API}/predict`, {method: "POST",
      headers: {"Content-Type": "application/json"}, body: JSON.stringify(p)});
  } catch {   // không kết nối được server -> ước tính tạm để vẫn xem được giao diện
    return offline();
  }
  if (r.status === 404 || r.status === 501)   // đang mở bằng web server tĩnh, không có API
    return offline();
  if (!r.ok) {                                  // server có chạy nhưng từ chối dữ liệu: báo lỗi thật
    let msg = `Server trả lỗi ${r.status}`;
    try { const e = await r.json(); if (Array.isArray(e.detail)) msg = e.detail.map(x => `${x.loc.slice(1).join(".")}: ${x.msg}`).join("; "); else if (e.detail) msg = e.detail; } catch {}
    return {error: msg};
  }
  return await r.json();
}

function renderFactors(factors) {
  const ul = $("rFactors");
  ul.hidden = !factors || !factors.length;
  if (ul.hidden) return;
  const max = Math.max(...factors.map(f => Math.abs(f.effect_pct)), 1);
  ul.innerHTML = `<li class="muted small"><span>Yếu tố ảnh hưởng nhiều nhất</span><span></span><span></span></li>` + factors.map(f => {
    const w = Math.abs(f.effect_pct) / max * 50, pos = f.effect_pct >= 0;
    return `<li><span>${esc(f.name)}</span><span class="f-bar"><i class="${pos ? "pos" : "neg"}" style="${pos ? "left:50%" : `left:${50 - w}%`};width:${w}%"></i></span><b>${pos ? "+" : ""}${fmt(f.effect_pct, 0)}%</b></li>`;
  }).join("");
}

function renderKnown(p, res) {
  const k = res.known, notes = [];
  if (p.du_an && k) notes.push(k.project > 0 ? `Dự án có ${k.project} tin trong dữ liệu huấn luyện.` : "Dự án chưa có trong dữ liệu huấn luyện, mô hình dùng mức giá của khu vực.");
  else if (p.duong && k) notes.push(k.street > 0 ? `Đường có ${k.street} tin trong dữ liệu huấn luyện.` : "Tên đường chưa có trong dữ liệu huấn luyện, mô hình dùng mức giá của phường.");
  else if (!p.phuong_xa) notes.push("Chưa chọn phường nên không dùng được tên đường; chọn phường và đường để dự đoán chính xác hơn.");
  $("rKnown").hidden = !notes.length;
  $("rKnown").textContent = notes.join(" ");
}

async function onSubmit(e) {
  e.preventDefault();
  const btn = e.submitter; btn.disabled = true;
  const p = payload(), res = await predict(p);
  btn.disabled = false;
  if (res.error) {
    $("out").hidden = true; $("empty").hidden = false;
    $("empty").innerHTML = ""; const s = document.createElement("span");
    s.className = "err"; s.textContent = "Không dự đoán được: " + res.error; $("empty").appendChild(s);
    return;
  }

  const base = baseline(p), delta = (res.gia_m2 / base.value - 1) * 100;
  const total = res.tong_gia_ty ?? res.gia_m2 * p.dien_tich / 1000;

  $("empty").hidden = true; $("out").hidden = false;
  $("rPrice").textContent = fmt(res.gia_m2);
  $("rTotal").textContent = fmt(total, 2);
  $("rRange").textContent = res.low != null ? `Khoảng ${res.interval_level ?? 80}%: ${fmt(res.low)} – ${fmt(res.high)} triệu/m²` : "";
  $("rRangeTotal").textContent = res.tong_low_ty != null ? `Tổng giá: ${fmt(res.tong_low_ty, 2)} – ${fmt(res.tong_high_ty, 2)} tỷ đồng` : "";
  $("rDelta").textContent = (delta >= 0 ? "+" : "") + fmt(delta, 0) + "%";
  $("barMark").style.left = Math.max(2, Math.min(98, 50 + delta / 2)) + "%";
  $("rBase").textContent = `Trung vị ${base.label}: ${fmt(base.value)} triệu/m²`;
  $("rSource").textContent = "Nguồn: " + res.model;
  renderFactors(res.factors);
  renderKnown(p, res);

  const warn = [];
  if (total > OPT.price_cap_ty)
    warn.push(`Dữ liệu huấn luyện chỉ có nhà đến ${fmt(OPT.price_cap_ty)} tỷ đồng, kết quả vượt mức này không đáng tin.`);
  if (OPT.provinces[p.tinh].count < FEW)
    warn.push(`${p.tinh} có rất ít dữ liệu.`);
  if (res.gia_m2 < 60 || res.gia_m2 >= 200)
    warn.push("Ở các mức giá rất thấp (< 60) hoặc rất cao (≥ 200 triệu/m²) khoảng dự đoán kém phủ hơn mức danh nghĩa.");
  $("rWarn").hidden = !warn.length;
  $("rWarn").textContent = warn.join(" ");
}

async function loadModels() {
  let ms = null;
  try { const r = await fetch(`${API}/models`); if (r.ok) ms = await r.json(); } catch {}
  if (!ms) { try { const r = await fetch("metrics.json"); if (r.ok) ms = await r.json(); } catch {} }
  if (!ms || !ms.length) return;
  const f = (v, d) => v == null ? "–" : fmt(v, d);
  $("modelRows").innerHTML = ms.map(m => `<tr${m.in_use ? ' class="in-use"' : ""}><td>${esc(m.name)}</td><td>${f(m.train_mae, 2)}</td>
    <td>${f(m.cv_mae, 2)}${m.cv_std != null ? ` ± ${fmt(m.cv_std, 2)}` : ""}</td><td class="hl">${f(m.mae, 2)}</td>
    <td>${f(m.rmse, 2)}</td><td>${f(m.r2, 3)}</td><td>${f(m.mape, 1)}%</td></tr>`).join("");
  $("modelsNote").textContent = "(tập kiểm tra strict, n = 4.445 tin)";
  $("models").hidden = false;
}

init().catch(() => {
  $("empty").innerHTML = '<span class="err">Không tải được options.json. Hãy chạy qua một web server (xem README).</span>';
});
