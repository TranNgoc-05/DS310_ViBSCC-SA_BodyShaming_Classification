#!/usr/bin/env python3
"""Kiểm tra một Gemini API key, KHÔNG cần cài thư viện (chỉ dùng thư viện chuẩn của Python).

Bước 1 (mặc định): gọi thử 1 câu đơn giản -> biết key có sống, model có đúng tên, có bị hết hạn mức không.
Bước 2 (--repo):   gửi N dòng gold thật với prompt thật của repo -> biết JSON có parse được không,
                   có bị bộ lọc an toàn chặn không (dữ liệu có lời xúc phạm), tốn bao nhiêu token mỗi dòng.

Key đặt trong biến môi trường GEMINI_API_KEY hoặc dòng GEMINI_API_KEY=... trong file .env (đừng gõ key vào lệnh).

Ví dụ:
  export GEMINI_API_KEY=...                       # Windows PowerShell: $env:GEMINI_API_KEY="..."
  python scripts/test_gemini_key.py --list        # liệt kê model dùng được với key này
  python scripts/test_gemini_key.py               # gọi thử 1 câu
  python scripts/test_gemini_key.py --repo --n 5  # thử bằng prompt + gold thật của repo
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
SAFETY_CATEGORIES = ["HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                     "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT"]


def load_key(cli_key: str | None) -> str | None:
    key = cli_key or os.environ.get("GEMINI_API_KEY")
    env = Path(".env")
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key or None


def call(method: str, path: str, key: str, body: dict | None = None, timeout: int = 90):
    """Return (http_status, json, seconds). status 0 = network error. The key goes in a header, never in the URL."""
    req = urllib.request.Request(
        BASE + path, method=method,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        data=json.dumps(body).encode("utf-8") if body is not None else None,
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8")), time.time() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            data = json.loads(raw)
        except ValueError:
            data = {"raw": raw[:500]}
        return e.code, data, time.time() - t0
    except (urllib.error.URLError, TimeoutError) as e:
        return 0, {"error": {"message": str(getattr(e, "reason", e))}}, time.time() - t0


def explain(status: int, data: dict) -> str:
    """Turn an HTTP error into a plain-language diagnosis."""
    blob = json.dumps(data, ensure_ascii=False)
    msg = ((data.get("error") or {}).get("message") or "")[:300] if isinstance(data, dict) else ""
    if status == 0:
        return f"Không kết nối được ({msg}). Kiểm tra mạng/VPN/proxy."
    if status == 400 and ("API key not valid" in blob or "API_KEY_INVALID" in blob):
        return "Key KHÔNG hợp lệ (sai ký tự, thiếu, hoặc đã bị xóa). Tạo lại key trong AI Studio."
    if status == 400 and "location is not supported" in blob.lower():
        return "Vùng/quốc gia hiện tại chưa được hỗ trợ cho Gemini API (thử vùng khác hoặc kiểm tra điều khoản của Google)."
    if status == 400:
        return f"Yêu cầu bị từ chối (400): {msg}"
    if status == 403:
        return f"Key bị từ chối (403): {msg}. Có thể key bị hạn chế, API chưa bật cho project, hoặc tài khoản bị khóa."
    if status == 404:
        return "Tên model không tồn tại với key này. Chạy với --list để xem tên đúng."
    if status == 429:
        where = "THEO NGÀY (hết hạn mức hôm nay, reset ~nửa đêm giờ Thái Bình Dương = khoảng 14h-15h chiều hôm sau theo giờ Việt Nam)" \
            if "PerDay" in blob else "THEO PHÚT (chỉ cần chờ vài chục giây rồi gọi chậm lại)" if "PerMinute" in blob \
            else "không rõ theo phút hay theo ngày (xem nội dung bên dưới)"
        return f"Hết hạn mức {where}. Chi tiết: {msg}"
    if status >= 500:
        return f"Lỗi phía Google ({status}). Thử lại sau."
    return f"HTTP {status}: {msg}"


def extract(data: dict):
    cands = data.get("candidates") or []
    text, finish = "", None
    if cands:
        finish = cands[0].get("finishReason")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    block = (data.get("promptFeedback") or {}).get("blockReason")
    return text, finish, block, (data.get("usageMetadata") or {})


def cmd_list(key: str) -> int:
    status, data, _ = call("GET", "/models?pageSize=200", key)
    if status != 200:
        print("X", explain(status, data))
        return 1
    names = sorted(m["name"].removeprefix("models/") for m in data.get("models", [])
                   if "generateContent" in m.get("supportedGenerationMethods", []))
    print(f"OK key hợp lệ. {len(names)} model dùng được generateContent. Các model 'flash'/'lite':")
    for n in names:
        if "flash" in n or "lite" in n:
            print("  ", n)
    return 0


def body_for(user: str, system: str | None, json_mode: bool, relax: bool, max_tokens: int) -> dict:
    gen = {"temperature": 0, "maxOutputTokens": max_tokens}
    if json_mode:
        gen["responseMimeType"] = "application/json"
    body: dict = {"contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if relax:
        body["safetySettings"] = [{"category": c, "threshold": "BLOCK_NONE"} for c in SAFETY_CATEGORIES]
    return body


def cmd_basic(key: str, model: str) -> int:
    status, data, sec = call("POST", f"/models/{model}:generateContent", key,
                             body_for("Trả lời đúng một từ: OK", None, False, False, 200))
    if status != 200:
        print("X", explain(status, data))
        return 1
    text, finish, block, usage = extract(data)
    print(f"OK key hoạt động với {model}  ({sec:.1f}s)")
    print(f"   trả lời: {text.strip()!r}  finishReason={finish}  blockReason={block}")
    print(f"   token: vào={usage.get('promptTokenCount')} ra={usage.get('candidatesTokenCount')}")
    print("   Tiếp theo: chạy lại với --repo để thử prompt + gold thật.")
    return 0


def cmd_repo(key: str, a) -> int:
    sys.path.insert(0, str(Path("src").resolve()))
    try:
        from labeler.config import load_config
        from labeler.io_utils import read_csv
        from labeler.prompt import build_system_prompt, user_message
        from labeler.sampling import check_gold
        from labeler.schema import parse_output
    except ImportError as e:
        print("X Chạy lệnh này từ thư mục gốc của repo (có thư mục src/) hoặc `pip install -e .` trước.", e)
        return 1
    cfg = load_config(a.config)
    system = build_system_prompt(cfg)
    rows, problems = check_gold(cfg, read_csv(cfg.gold_path))
    if not rows:
        print("X gold không dùng được:", problems[:3])
        return 1
    rows = random.Random(0).sample(rows, min(a.n, len(rows)))
    print(f"Thử {len(rows)} dòng gold với {a.model} (prompt hệ thống ~{len(system)} ký tự, nghỉ {a.delay}s giữa các lượt)\n")

    st = dict(ok=0, parse_fail=0, blocked=0, http_err=0, exact=0, p_tok=0, o_tok=0, t_tok=0, secs=0.0)
    stop = None
    for i, r in enumerate(rows, 1):
        status, data, sec = call("POST", f"/models/{a.model}:generateContent", key,
                                 body_for(user_message(r[cfg.text_col]), system, True, a.relax_safety, a.max_tokens))
        st["secs"] += sec
        if status != 200:
            st["http_err"] += 1
            print(f"[{i}] X {explain(status, data)}")
            if status in (400, 403, 404) or (status == 429 and "PerDay" in json.dumps(data)):
                stop = "dừng sớm vì lỗi không thể tự hết"
                break
            time.sleep(a.delay)
            continue
        text, finish, block, usage = extract(data)
        st["p_tok"] += usage.get("promptTokenCount") or 0
        st["o_tok"] += usage.get("candidatesTokenCount") or 0
        st["t_tok"] += usage.get("thoughtsTokenCount") or 0
        if block or finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION") or not text.strip():
            st["blocked"] += 1
            print(f"[{i}] ! KHÔNG có đáp án (blockReason={block}, finishReason={finish}). "
                  f"Nếu lặp lại nhiều: thử thêm --relax-safety.")
        else:
            parsed, err = parse_output(text, cfg)
            if parsed is None:
                st["parse_fail"] += 1
                print(f"[{i}] ! JSON không hợp lệ: {err} | finishReason={finish} | {text[:120]!r}")
            else:
                st["ok"] += 1
                pred = {t: parsed[t]["label"] for t in cfg.tasks}
                hit = all(pred[t] == r[t].strip() for t in cfg.tasks)
                st["exact"] += hit
                print(f"[{i}] OK {'|'.join(pred.values()):<22} gold={'|'.join(r[t].strip() for t in cfg.tasks):<22} "
                      f"{'khớp' if hit else 'lệch'}  {sec:.1f}s")
        time.sleep(a.delay)

    n_ok = st["ok"] + st["parse_fail"] + st["blocked"]
    print("\n=== Tóm tắt ===")
    print(f"dùng được: {st['ok']}/{len(rows)}   JSON lỗi: {st['parse_fail']}   bị chặn/rỗng: {st['blocked']}   lỗi HTTP: {st['http_err']}")
    if st["ok"]:
        print(f"khớp gold cả 3 trục: {st['exact']}/{st['ok']}  (chỉ để tham khảo; đánh giá thật dùng `labeler eval`)")
    if n_ok:
        pt, ot, th = st["p_tok"] / n_ok, st["o_tok"] / n_ok, st["t_tok"] / n_ok
        print(f"token trung bình mỗi dòng: vào={pt:.0f}  ra={ot:.0f}" + (f"  suy luận ẩn={th:.0f}" if th else "")
              + f"  | thời gian {st['secs'] / n_ok:.1f}s/dòng")
        print(f"=> 5.000 dòng ≈ {pt * 5000 / 1e6:.1f}M token vào, {(ot + th) * 5000 / 1e6:.2f}M token ra, 5.000 lượt gọi (RPD cần >= 5.000/số tài khoản)")
    if stop:
        print("Đã", stop + ".")
    bad = st["parse_fail"] + st["blocked"] + st["http_err"]
    print("KẾT LUẬN:", "key dùng được cho dự án." if st["ok"] and not bad else
          "chưa ổn, xem các dòng ! / X ở trên." if bad else "chưa có kết quả hợp lệ.")
    return 0 if st["ok"] and not bad else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gemini-2.5-flash-lite", help="mặc định: %(default)s (xem tên thật bằng --list)")
    p.add_argument("--list", action="store_true", help="liệt kê model dùng được")
    p.add_argument("--repo", action="store_true", help="thử bằng prompt + gold thật của repo")
    p.add_argument("--n", type=int, default=5, help="số dòng gold khi dùng --repo")
    p.add_argument("--delay", type=float, default=6.0, help="giây nghỉ giữa các lượt (6s ~ 10 lượt/phút)")
    p.add_argument("--max-tokens", type=int, default=1000)
    p.add_argument("--relax-safety", action="store_true", help="đặt ngưỡng chặn an toàn = BLOCK_NONE (chỉ dùng nếu bị chặn)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--key", help="không khuyến khích: key sẽ lộ trong lịch sử lệnh")
    a = p.parse_args()

    key = load_key(a.key)
    if not key:
        print("X Chưa có key. Đặt biến GEMINI_API_KEY hoặc thêm dòng GEMINI_API_KEY=... vào file .env")
        return 1
    print(f"(key: ...{key[-4:]}, model: {a.model})")
    if a.list:
        return cmd_list(key)
    return cmd_repo(key, a) if a.repo else cmd_basic(key, a.model)


if __name__ == "__main__":
    raise SystemExit(main())
