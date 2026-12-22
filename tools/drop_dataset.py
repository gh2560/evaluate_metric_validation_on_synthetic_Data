"""Bỏ toàn bộ câu của một nguồn dữ liệu (mặc định: PhoMT) khỏi danh sách chấm và khỏi các phiếu chấm.

Dùng khi nhóm quyết định không chấm phần PhoMT nữa (vd vì câu đích PhoMT lệch nhiều).

    python tools/drop_dataset.py              # xem trước sẽ bỏ gì (KHÔNG sửa file)
    python tools/drop_dataset.py --apply      # thực hiện

Tool sẽ:
  1. Sao lưu data/phase2_items.csv và mọi annotations/phase2_*.csv, log_*.jsonl vào
     data/backup_drop_<dataset>_<thời gian>/  (không xoá gì vĩnh viễn).
  2. Bỏ các câu của <dataset> khỏi data/phase2_items.csv -> tool chấm chỉ còn hiện các câu còn lại.
  3. Bỏ các dòng tương ứng khỏi từng phiếu annotations/phase2_<tên>.csv (kể cả điểm đã chấm cho các câu đó).
     File log_<tên>.jsonl giữ nguyên làm lịch sử.
  4. Ghi "excluded_datasets" vào data/phase2_meta.json để ghi nhận.

Chạy lại nhiều lần không sao: lần sau chỉ dọn thêm phiếu mới nhận về (vd phiếu bạn cùng nhóm gửi lại
vẫn còn dòng PhoMT), không đụng gì nếu không còn gì để bỏ.
Chỉ dùng thư viện chuẩn của Python.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import socket
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write_csv(path: Path, cols: list[str], rows: list[dict], bom: bool) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def has_bom(path: Path) -> bool:
    return path.read_bytes()[:3] == b"\xef\xbb\xbf"


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="phomt", help="nguồn cần bỏ (giá trị cột 'dataset'), mặc định phomt")
    ap.add_argument("--items", default=str(ROOT / "data" / "phase2_items.csv"))
    ap.add_argument("--ann", default=str(ROOT / "annotations"), help="thư mục phiếu chấm")
    ap.add_argument("--apply", action="store_true", help="thực hiện thật (mặc định chỉ xem trước)")
    ap.add_argument("--force", action="store_true", help="bỏ qua cảnh báo tool chấm đang chạy")
    a = ap.parse_args()

    items_path, ann_dir = Path(a.items), Path(a.ann)
    if not items_path.exists():
        sys.exit(f"Không thấy {items_path}")
    cols, items = read_csv(items_path)
    if "dataset" not in cols:
        sys.exit(f"{items_path} không có cột 'dataset' -> không biết câu nào thuộc nguồn nào.")

    drop_ids = {r["item_id"] for r in items if r["dataset"] == a.dataset}
    keep = [r for r in items if r["dataset"] != a.dataset]
    sheets = sorted(p for p in ann_dir.glob("phase2_*.csv")) if ann_dir.exists() else []

    print(f"Danh sách chấm: {len(items)} câu -> bỏ {len(drop_ids)} câu '{a.dataset}' -> còn {len(keep)} câu")
    if keep:
        print("  còn lại theo nguồn:", dict(Counter(r["dataset"] for r in keep)))
        if "system" in cols:
            print("  còn lại theo hệ thống dịch:", dict(sorted(Counter(r["system"] for r in keep).items())))
    # Dòng phiếu bị bỏ = mọi item_id KHÔNG còn trong danh sách chấm (không chỉ drop_ids của lần này):
    # lần chạy sau items đã sạch PhoMT nên drop_ids rỗng, nhưng phiếu bạn cùng nhóm gửi về vẫn cần lọc.
    keep_src = {r["item_id"]: r.get("src", "").strip() for r in keep}
    plan = []
    for p in sheets:
        scols, rows = read_csv(p)
        gone = [r for r in rows if r.get("item_id") not in keep_src]
        scored = sum(1 for r in gone if (r.get("score_0_100") or "").strip())
        plan.append((p, scols, rows, gone))
        print(f"  {p.name}: bỏ {len(gone)} dòng (trong đó {scored} câu đã chấm)")
        # Kiểm tra phiếu có cùng phiên bản danh sách câu không (vd phiếu cũ 120 câu PhoMT -> item_id trùng số
        # nhưng là câu khác). Không tự sửa, chỉ cảnh báo.
        lech = [r["item_id"] for r in rows if r.get("item_id") in keep_src and "source_vi" in r
                and keep_src[r["item_id"]] and (r["source_vi"] or "").strip() != keep_src[r["item_id"]]]
        if lech:
            print(f"  ⚠ {p.name}: {len(lech)} dòng có câu nguồn KHÁC danh sách hiện tại (vd item {lech[:5]}) "
                  f"-> phiếu này có thể làm trên file items cũ, kiểm tra trước khi dùng!")

    if not drop_ids and not any(g for *_, g in plan):
        print("Không còn gì để bỏ.")
        return
    if not keep:
        sys.exit("Bỏ nguồn này thì không còn câu nào để chấm -> dừng.")
    if not a.apply:
        print("\n(Chỉ xem trước. Thêm --apply để thực hiện.)")
        return
    if port_in_use(8765) and not a.force:
        sys.exit("Tool chấm điểm đang chạy (cổng 8765). Tắt nó (Ctrl + C) rồi chạy lại lệnh này, "
                 "nếu không tool sẽ vẫn dùng danh sách câu cũ trong bộ nhớ. (Hoặc thêm --force.)")

    stamp = f"backup_drop_{a.dataset}_{datetime.now():%Y%m%d_%H%M%S}"
    backup, k = items_path.parent / stamp, 1
    while backup.exists():  # chạy 2 lần trong cùng 1 giây -> không ghi đè bản sao lưu trước
        backup, k = items_path.parent / f"{stamp}_{k}", k + 1
    (backup / "annotations").mkdir(parents=True)
    shutil.copy2(items_path, backup / items_path.name)
    for p in list(sheets) + sorted(ann_dir.glob("log_*.jsonl")):
        shutil.copy2(p, backup / "annotations" / p.name)

    if drop_ids:
        write_csv(items_path, cols, keep, bom=has_bom(items_path))
    for p, scols, rows, gone in plan:
        if gone:
            write_csv(p, scols, [r for r in rows if r.get("item_id") in keep_src], bom=has_bom(p))

    meta_path = items_path.parent / "phase2_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["excluded_datasets"] = sorted(set(meta.get("excluded_datasets", [])) | {a.dataset})
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    print(f"\n✓ Xong. Bản sao lưu: {backup}")
    print("Tiếp theo:")
    print("  - Mở lại tool chấm: python annotation_tool/server.py  (sẽ in số câu mới)")
    print("  - Ai chấm trên máy riêng: gửi lại họ file data/phase2_items.csv mới để thay file cũ.")
    print("    Phiếu họ gửi về nếu còn dòng PhoMT thì bỏ vào annotations/ rồi chạy lại lệnh này.")


if __name__ == "__main__":
    main()
