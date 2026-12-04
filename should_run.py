# -*- coding: utf-8 -*-
"""
15分ごとに起動され、今回どの更新をするかを決める（GitHub Actions 用）   v7.5
  試合日 : 15分ごとに quick（投票率・オッズ・確定結果）
           3時間ごと、または前回のフル更新のあとに試合が終わっていれば full（学習も更新）
  それ以外: 1時間ごとに full
  深夜1〜7時: 試合がなければ 3時間ごと
結果は GITHUB_OUTPUT に mode=full|quick|skip で書き出す。
"""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")
META = Path(__file__).resolve().parent / "data" / "run_meta.json"
MATCH_MIN = 150


def decide(now, meta, event):
    if event != "schedule":
        return "full", "手動・コード更新による実行"
    if not meta.get("last_full"):
        return "full", "初回"
    lf = datetime.fromisoformat(meta["last_full"])
    la = datetime.fromisoformat(meta.get("last_any") or meta["last_full"])
    kos = [datetime.fromisoformat(k) for k in meta.get("kickoffs", [])]
    today = [k for k in kos if k.date() == now.date()]
    # 試合日：最初のキックオフ6時間前〜最後の試合終了2時間後
    if today:
        start = min(today) - timedelta(hours=6)
        end = max(today) + timedelta(minutes=MATCH_MIN + 120)
        if start <= now <= end:
            ended = [k for k in today if lf < k + timedelta(minutes=MATCH_MIN) <= now]
            if ended:
                return "full", f"試合終了（{len(ended)}試合）を結果と学習に反映"
            if now - lf >= timedelta(hours=3):
                return "full", "試合日の定期フル更新"
            if now - la >= timedelta(minutes=12):
                return "quick", "試合日のこまめな更新"
            return "skip", "前回の更新から12分以内"
    gap = timedelta(hours=3) if 1 <= now.hour < 7 else timedelta(minutes=55)
    if now - lf >= gap:
        return "full", "定期更新"
    return "skip", "前回のフル更新から間もない"


def main():
    now = datetime.now(JST)
    try:
        meta = json.loads(META.read_text(encoding="utf-8"))
    except Exception:
        meta = {}
    mode, why = decide(now, meta, os.environ.get("EVENT", "schedule"))
    print(f"{now:%m/%d %H:%M} 更新の種類: {mode}（{why}）")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"mode={mode}\n")


if __name__ == "__main__":
    main()
