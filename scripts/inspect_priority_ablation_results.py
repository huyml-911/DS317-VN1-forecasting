import json
from pathlib import Path

RESULT = Path("kaggle_priority_top_contributor_feature_ablation/audit_2026-11-30/priority_results/results.json")
ALLOWED = {"new_selection_2020_2022", "old_2022_validation"}

with RESULT.open(encoding="utf-8") as f:
    data = json.load(f)

protocol = data.get("protocol", {})
origins = {
    "new_selection_2020_2022": protocol.get("selection_origins", []),
    "old_2022_validation": protocol.get("old_2022_validation_origins", []),
}
if data.get("cutoff") != "2022-12-31":
    raise SystemExit("Lỗi: cutoff không khớp đăng ký; dừng đọc kết quả.")
if set(origins) != ALLOWED or len(origins["new_selection_2020_2022"]) != 29 or len(origins["old_2022_validation"]) != 4:
    raise SystemExit("Lỗi: giao thức trong artifact không khớp các origin được phép.")
if any(o > 118 for values in origins.values() for o in values):
    raise SystemExit("Lỗi: phát hiện origin ngoài phạm vi cutoff; dừng đọc kết quả.")

coverage = data.get("origin_coverage", [])
if any(row.get("origin", 999) > 118 or row.get("target_last_eligible", "9999") > "2022-12-31" for row in coverage):
    raise SystemExit("Lỗi: origin hoặc tuần đích vượt cutoff; dừng đọc kết quả.")

print(f"Trạng thái: {data.get('status')}; cutoff: {data['cutoff']}; seed: {data.get('seed')}; scikit-learn: {data.get('sklearn')}")
print(f"Origin: selection mới {len(origins['new_selection_2020_2022'])}; validation cũ 2022 {len(origins['old_2022_validation'])}; confirmation/test không thuộc protocol.")
print(f"Coverage: {len(coverage)} origin có kết quả; tuần đích chấm {sum(row.get('target_weeks_scored', 0) for row in coverage)}; origin 118 chấm {next((row.get('target_weeks_scored') for row in coverage if row.get('origin') == 118), 'không có')} tuần.")

print("\nSo sánh Before / After (điểm VN1, MAE, bias; số origin):")
print("experiment | split | metric | before VN1/MAE/bias/n | after VN1/MAE/bias/n")
for row in data.get("scores", []):
    if row.get("split") not in ALLOWED:
        continue
    before = row.get("before") or {}
    after = row.get("after") or {}
    def fmt(summary):
        if not summary:
            return "không có"
        return "/".join(str(summary.get(k, "-")) for k in ("vn1", "mae", "bias", "origins"))
    print(f"{row.get('experiment')} | {row.get('split')} | {row.get('metric')} | {fmt(before)} | {fmt(after)}")

print("\nĐộ phủ theo quý lịch (số origin, tuần đích, horizon giao quý, horizon một phần):")
quarters = {}
for row in data.get("quarter_coverage", []):
    origin = row.get("origin", 999)
    if origin > 118:
        continue
    q = row.get("quarter")
    item = quarters.setdefault(q, {"origins": set(), "weeks": 0, "cross": 0, "partial": 0})
    item["origins"].add(origin)
    item["weeks"] += row.get("eligible_target_weeks", 0)
    item["cross"] += bool(row.get("horizon_crosses_quarter"))
    item["partial"] += bool(row.get("partial_quarter_horizon"))
for q, item in sorted(quarters.items()):
    n = len(item["origins"])
    flag = " CẢNH BÁO: dưới 3 origin" if n < 3 else ""
    print(f"Q{q}: {n} origin, {item['weeks']} tuần, {item['cross']} horizon giao quý, {item['partial']} horizon một phần{flag}")
