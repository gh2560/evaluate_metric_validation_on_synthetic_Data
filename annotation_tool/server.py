"""
Tool chấm điểm bản dịch (Giai đoạn 2) — chạy trên localhost, chỉ dùng thư viện chuẩn của Python.

Chạy (từ thư mục gốc của repo):
    python annotation_tool/server.py
rồi mở http://127.0.0.1:8765

Đầu vào : data/phase2_items.csv   (do notebook 02 tạo ở mục 2; cột item_id, src, ref, mt)
Đầu ra  : annotations/phase2_<tên người chấm>.csv   (notebook 02 mục 4 đọc lại)
          annotations/log_<tên người chấm>.jsonl     (nhật ký mọi lần lưu, để truy vết)

Mỗi người chấm có file riêng -> nhiều người chấm song song không ghi đè lên nhau.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import threading
import zlib
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
SHEET_COLS = ["item_id", "source_vi", "reference_en", "translation_en", "score_0_100", "comment", "updated_at"]


class Store:
    def __init__(self, items_path: Path, out_dir: Path, show_reference: bool):
        self.items_path, self.out_dir, self.show_reference = items_path, out_dir, show_reference
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.items = self._load_items()

    def _load_items(self) -> dict[int, dict]:
        if not self.items_path.exists():
            raise SystemExit(f"Không thấy {self.items_path}. Hãy chạy notebook 02 tới hết mục 2 trước.")
        with self.items_path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        missing = {"item_id", "src", "ref", "mt"} - set(rows[0] if rows else {})
        if missing:
            raise SystemExit(f"{self.items_path} thiếu cột: {missing}")
        return {int(r["item_id"]): {"src": r["src"], "ref": r["ref"], "mt": r["mt"]} for r in rows}

    def sheet_path(self, name: str) -> Path:
        return self.out_dir / f"phase2_{name}.csv"

    def _read_sheet(self, name: str) -> dict[int, dict]:
        p = self.sheet_path(name)
        if not p.exists():
            return {}
        with p.open(encoding="utf-8-sig", newline="") as f:
            return {int(r["item_id"]): r for r in csv.DictReader(f)}

    def _order(self, name: str) -> list[int]:
        ids = sorted(self.items)
        random.Random(zlib.crc32(name.encode())).shuffle(ids)  # thứ tự riêng, cố định cho mỗi người
        return ids

    def _write_sheet(self, name: str, saved: dict[int, dict]) -> None:
        p = self.sheet_path(name)
        tmp = p.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SHEET_COLS)
            w.writeheader()
            for iid in self._order(name):
                it, s = self.items[iid], saved.get(iid, {})
                w.writerow({"item_id": iid, "source_vi": it["src"], "reference_en": it["ref"],
                            "translation_en": it["mt"], "score_0_100": s.get("score_0_100", ""),
                            "comment": s.get("comment", ""), "updated_at": s.get("updated_at", "")})
        os.replace(tmp, p)  # ghi nguyên tử: không bao giờ để lại file hỏng nửa chừng

    def session(self, name: str) -> dict:
        with self.lock:
            saved = self._read_sheet(name)
            if not self.sheet_path(name).exists():
                self._write_sheet(name, saved)
        out = []
        for iid in self._order(name):
            it, s = self.items[iid], saved.get(iid, {})
            out.append({"item_id": iid, "src": it["src"], "mt": it["mt"],
                        "ref": it["ref"] if self.show_reference else None,
                        "score": float(s["score_0_100"]) if s.get("score_0_100") not in (None, "") else None,
                        "comment": s.get("comment", "")})
        return {"annotator": name, "show_reference": self.show_reference, "items": out}

    def save(self, name: str, item_id: int, score, comment: str) -> dict:
        if item_id not in self.items:
            raise ValueError(f"item_id {item_id} không tồn tại")
        if score is not None:
            score = float(score)
            if not 0 <= score <= 100:
                raise ValueError("Điểm phải trong khoảng 0–100")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.lock:
            saved = self._read_sheet(name)
            saved[item_id] = {"score_0_100": "" if score is None else (int(score) if score == int(score) else score),
                              "comment": (comment or "").replace("\r", " ").strip()[:1000], "updated_at": now}
            self._write_sheet(name, saved)
            with (self.out_dir / f"log_{name}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": now, "item_id": item_id, "score": score, "comment": comment},
                                   ensure_ascii=False) + "\n")
            done = sum(1 for r in saved.values() if r.get("score_0_100") not in (None, ""))
        return {"ok": True, "done": done, "total": len(self.items)}

    def progress(self) -> list[dict]:
        res = []
        for p in sorted(self.out_dir.glob("phase2_*.csv")):
            name = p.stem[len("phase2_"):]
            if not NAME_RE.match(name):
                continue
            saved = self._read_sheet(name)
            done = sum(1 for r in saved.values() if r.get("score_0_100") not in (None, ""))
            res.append({"annotator": name, "done": done, "total": len(self.items)})
        return res


def make_handler(store: Store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # gọn log
            if "/api/score" in (args[0] if args else ""):
                return
            super().log_message(fmt, *args)

        def _json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _name(self, raw):
            if not raw or not NAME_RE.match(raw):
                raise ValueError("Tên người chấm chỉ gồm chữ không dấu, số, '_' hoặc '-' (tối đa 32 ký tự)")
            return raw

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path in ("/", "/index.html"):
                    body = (STATIC / "index.html").read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif u.path == "/api/session":
                    name = self._name(parse_qs(u.query).get("annotator", [""])[0])
                    self._json(store.session(name))
                elif u.path == "/api/progress":
                    self._json(store.progress())
                else:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except ValueError as e:
                self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

        def do_POST(self):
            if urlparse(self.path).path != "/api/score":
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            try:
                n = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(n) or b"{}")
                name = self._name(data.get("annotator"))
                self._json(store.save(name, int(data["item_id"]), data.get("score"), data.get("comment", "")))
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Tool chấm điểm bản dịch vi→en (GĐ2)")
    ap.add_argument("--items", default=str(ROOT / "data" / "phase2_items.csv"))
    ap.add_argument("--out", default=str(ROOT / "annotations"))
    ap.add_argument("--host", default="127.0.0.1",
                    help="Mặc định chỉ máy này truy cập được. Dùng 0.0.0.0 để thành viên khác trong cùng mạng LAN vào chấm.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--hide-reference", action="store_true", help="Không hiển thị câu đích cho người chấm")
    a = ap.parse_args()

    store = Store(Path(a.items), Path(a.out), show_reference=not a.hide_reference)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(store))
    print(f"Tool chấm điểm: {len(store.items)} câu | ghi vào {Path(a.out).resolve()}")
    print(f"Mở trình duyệt: http://{'127.0.0.1' if a.host in ('127.0.0.1', 'localhost') else a.host}:{a.port}")
    if a.host not in ("127.0.0.1", "localhost"):
        print("⚠ Đang mở cho các máy khác trong mạng truy cập (không có đăng nhập). Chỉ dùng trong mạng tin cậy.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng.")


if __name__ == "__main__":
    main()
