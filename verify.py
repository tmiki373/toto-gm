# -*- coding: utf-8 -*-
"""
反映前の点検（サイトには反映しない）   v8.3

ファイルを差し替えたときに一度だけ、GitHub Actions の「verify」から手動で実行する。
保存データも公開サイトも変更しない。結果は Actions の Summary と verify_report.md に出る。

点検すること（2つだけ）
  1) ファイルの確認 : 必要なファイルがそろっていて、古い版や不要なファイルが残っていないか
  2) 通し確認       : 本番と同じ更新処理を一度通し、最後まで動くか・表示データに矛盾がないか
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT, FAILS, WARNS = [], [], []


def say(s=""):
    OUT.append(s)
    print(s, flush=True)


def ok(cond, msg, warn=False):
    if cond:
        say(f"- ✅ {msg}")
    elif warn:
        WARNS.append(msg)
        say(f"- ⚠️ {msg}")
    else:
        FAILS.append(msg)
        say(f"- ❌ {msg}")
    return cond


def check_files():
    say("## 1. ファイルの確認")
    need = ["engine.py", "review.py", "learning.py", "improve.py", "guard.py", "updater.py",
            "should_run.py", "requirements.txt", "web/index.html", ".github/workflows/update.yml"]
    for fn in need:
        ok((ROOT / fn).exists(), f"{fn} がある")
    for fn in ["build_site.py", "benchmark.py", ".github/workflows/benchmark.yml"]:
        ok(not (ROOT / fn).exists(), f"{fn} は削除済み（不要になったファイル）", warn=True)
    yml = ROOT / ".github" / "workflows" / "update.yml"
    if yml.exists():
        ok("python updater.py" in yml.read_text(encoding="utf-8"), "update.yml が updater.py を実行する版")
    html = ROOT / "web" / "index.html"
    if html.exists():
        ok("recBox" in html.read_text(encoding="utf-8"), "web/index.html は直近5試合を『古→新』で表示する版", warn=True)

    sys.path.insert(0, str(ROOT))
    try:
        import engine as E
        import improve as IM
        import learning as LRN
        import review as R
        import updater as U
    except Exception:
        ok(False, "Python のファイルを読み込める:\n```\n" + traceback.format_exc()[-1500:] + "\n```")
        return None
    ok(hasattr(E, "parse_winner_odds"), "engine.py は v7 以降")
    ok(hasattr(R, "record_market"), "review.py は v7 以降")
    ok(hasattr(LRN, "fit_market"), "learning.py は v7 以降")
    ok(hasattr(IM, "load_vote_shift"), "improve.py は v7.6 以降")
    ok(hasattr(U, "to_payload") and hasattr(U, "scorecard"), "updater.py は v8.2 以降")
    return E, U


def check_run(E, U):
    say("\n## 2. 通し確認（本番と同じ処理・サイトには反映しない）")
    pw = os.environ.get("SITE_PASSWORD") or "verify"
    t0 = time.time()
    try:
        snap = U.refresh(password=pw, mode="full", log=lambda m: None)
    except Exception:
        ok(False, "更新処理が最後まで動く:\n```\n" + traceback.format_exc()[-1500:] + "\n```")
        return
    ok(True, f"更新処理が最後まで動く（{time.time() - t0:.0f}秒）")
    ok(not snap["errors"], "取得エラーなし" + (f"（{snap['errors']}）" if snap["errors"] else ""), warn=True)
    try:
        payload = U.to_payload(snap)
        json.dumps(payload, allow_nan=False, default=str)
    except ValueError as e:
        ok(False, f"表示用データに欠損値（NaN）がない: {e}")
        return
    except Exception:
        ok(False, "表示用データを作れる:\n```\n" + traceback.format_exc()[-1500:] + "\n```")
        return
    ok(True, "表示用データを作れる（欠損値なし）")

    kinds = payload["kinds"]
    ok(len(kinds) >= 1, f"表示する回がある（{', '.join(k['label'] for k in kinds)}）")
    for k in kinds:
        rows = k["rows"]
        good = all(abs(sum(r["p"]) - 1) < 0.01 for r in rows if r.get("p"))
        if k["kind"] == "totoGOAL3":
            good = good and all(abs(sum(r["g_h"]) - 1) < 0.01 and abs(sum(r["g_a"]) - 1) < 0.01 for r in rows)
        ok(good, f"{k['label']}: 確率の合計が100%")
        e = snap["state"].get("archive", {}).get(f"{k['round']}|{k['kind']}")
        ok(not (e and e.get("finished")), f"{k['label']}: 結果が出そろった回ではない")
    teams = set(snap["res"]["home"]) | set(snap["res"]["away"])
    bad = [x for x in snap["state"].get("ledger", []) if x.get("home") not in teams]
    ok(not bad, "学習用の記録に過去データのない試合（海外など）が混ざっていない")
    sc = (snap.get("learning") or {}).get("scorecard")
    say(f"- ℹ️ 実力スコア: {U.scorecard_text(sc)}")


def main():
    say(f"# 反映前の点検（{pd.Timestamp.now(tz='Asia/Tokyo'):%Y/%m/%d %H:%M}）\n")
    mods = check_files()
    if mods and not FAILS:
        try:
            check_run(*mods)
        except Exception:
            ok(False, "通し確認が最後まで動く:\n```\n" + traceback.format_exc()[-1500:] + "\n```")
    elif mods:
        say("\n（ファイルの確認で❌があるため、通し確認は省略しました）")
    say("\n## 結論")
    if FAILS:
        say("**❌ 問題があります。下の項目を直してから update を実行してください。**")
        for x in FAILS:
            say(f"- {x.splitlines()[0]}")
    else:
        say("**✅ 問題なし。update を実行してサイトに反映して大丈夫です。**")
    for x in WARNS:
        say(f"- ⚠️ {x}")
    text = "\n".join(OUT)
    (ROOT / "verify_report.md").write_text(text, encoding="utf-8")
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
