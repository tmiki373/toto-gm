# -*- coding: utf-8 -*-
"""
実データでの検証（サイトには反映しない）   v8.2
  GitHub Actions の「verify」ワークフローから手動で実行する。結果は Actions の Summary と verify_report.md に出る。
  保存データも公開サイトも更新しない。

  1) ファイルの確認
  2) 補正の検証（実データ・時間順の答え合わせ）と、使われる補正の判定（guard.py のチャンピオン方式）
  3) 全体の通し確認（updater.py の更新処理を一度通し、表示データに矛盾がないかを点検）
v8.2: build_site.py を updater.py に集約したのに合わせて変更
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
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
    import engine as E
    import improve as IM
    import learning as LRN
    import review as R
    import updater as U
    ok(hasattr(E, "parse_winner_odds") and hasattr(E.Stacker, "explain"), "engine.py は v7 以降")
    ok(hasattr(R, "record_market") and hasattr(R, "update_ledger"), "review.py は v7 以降")
    ok(hasattr(LRN, "fit_market") and hasattr(LRN, "training_set"), "learning.py は v7 以降")
    ok(hasattr(U, "to_payload") and hasattr(U, "scorecard"), "updater.py は v8.2（サイト出力を集約した版）")
    ok(hasattr(IM, "load_vote_shift"), "improve.py は v7.6 以降")
    ok((ROOT / "guard.py").exists(), "guard.py がある")
    ok((ROOT / "should_run.py").exists(), "should_run.py がある")
    ok(not (ROOT / "build_site.py").exists(), "build_site.py は削除済み（updater.py に集約）", warn=True)
    yml = ROOT / ".github" / "workflows" / "update.yml"
    ok(yml.exists() and "python updater.py" in yml.read_text(encoding="utf-8"),
       "update.yml が updater.py を実行する版")
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8") if (ROOT / "web" / "index.html").exists() else ""
    ok("recBox" in html, "web/index.html は直近5試合を『古→新』で表示する版", warn=True)
    return E, IM, LRN, R, U


def per_ll(Q, y):
    return -np.log(np.clip(Q[np.arange(len(y)), y], 1e-9, 1))


def verify_corrections(E, IM, LRN, R, U):
    say("\n## 2. 補正の検証（実データ・時間順の答え合わせ）")
    import guard as GD
    t0 = time.time()
    IM.install(print)
    state = R.load_state(U.DATA, os.environ.get("SITE_PASSWORD"), print)
    IM.load_vote_shift(state, log=print)
    L = state.get("learning", {})
    res = E.clean_res(E.fetch_results(U.DATA / "cache", refresh=False, log=print), log=print)
    res = U.drop_unfinished(res, U.kickoff_map(state, []), print)
    U.prune_ledger(state, res, print)
    IM.fetch_other_schedule(U.DATA / "cache", print)
    M = E.train(res, hp=L.get("hp"), log=lambda m: None)
    P, F, y, w, src = LRN.training_set(M, state)
    say(f"\n使用データ: 試合結果 {len(res)}試合・検証の対象 {len(y)}試合（うち toto対象 {int((src == 1).sum())}）")

    res_g, te, folds = GD.walk_forward(P, F, y, w, GD.candidates(L))
    wt = w[te]
    say("\n| 候補 | 対数損失 | 本命的中 |")
    say("|---|---|---|")
    for k, r in res_g.items():
        say(f"| {GD.NAMES[k]} | {np.sum(wt * r['ll']) / wt.sum():.4f} | "
            f"{np.sum(wt * (r['Q'].argmax(1) == y[te])) / wt.sum():.1%} |")
    champ = L.get("guard", {}).get("choice", "greedy")
    choice, notes = GD.decide(res_g, wt, folds, champ)
    for nt in notes:
        say(f"- {nt}")
    say(f"- **本番で使われる補正: {GD.NAMES[choice]}**（いま使っているもの: {GD.NAMES.get(champ, champ)}）")
    c = GD.compare(res_g["none"], res_g[choice], wt, folds)
    ok(c["dll"] >= 0 or c["p"] > 1 - GD.CONF,
       f"使われる補正は『補正なし』より悪くない（対数損失 {c['dll']:+.4f}・良くなる確率 {c['p']:.0%}）")

    say("\n### 実力スコア（このサイト vs 投票率・市場）")
    sc = U.scorecard(state, res, log=lambda m: None)
    say(f"- {U.scorecard_text(sc)}")
    say(f"- 判定に必要な試合数の目安: {U.SCORE_MIN}試合（Ｊリーグ全試合の記録）")
    say(f"\n（所要時間 {time.time() - t0:.0f}秒）")


def verify_pipeline(E, U):
    say("\n## 3. 全体の通し確認（本番と同じ処理・サイトには反映しない）")
    pw = os.environ.get("SITE_PASSWORD") or "verify"
    t0 = time.time()
    try:
        snap = U.refresh(password=pw, mode="full", log=lambda m: None)
    except Exception:
        ok(False, "更新処理が最後まで動く:\n```\n" + traceback.format_exc()[-1500:] + "\n```")
        return
    ok(True, f"更新処理が最後まで動く（{time.time() - t0:.0f}秒）")
    ok(not snap["errors"], "更新処理のエラー表示なし" + (f"（{snap['errors']}）" if snap["errors"] else ""), warn=True)
    try:
        payload = U.to_payload(snap)
        json.dumps(payload, allow_nan=False, default=str)
        ok(True, "表示用データに欠損値（NaN）がない")
    except ValueError as e:
        ok(False, f"表示用データに欠損値（NaN）がある: {e}")
        return
    except Exception:
        ok(False, "表示用データを作れる:\n```\n" + traceback.format_exc()[-1500:] + "\n```")
        return
    kinds = payload["kinds"]
    names = ", ".join(k["label"] for k in kinds)
    ok(len(kinds) >= 1, f"表示する回がある（{names}）")
    today = E.now_jst().date()
    for k in kinds:
        rows = k["rows"]
        ok(all(abs(sum(r["p"]) - 1) < 0.01 for r in rows if r.get("p")), f"{k['label']}: 各試合の確率の合計が100%")
        if k["kind"] == "totoGOAL3":
            ok(all(abs(sum(r["g_h"]) - 1) < 0.01 and abs(sum(r["g_a"]) - 1) < 0.01 for r in rows),
               f"{k['label']}: 得点の確率の合計が100%")
        n_ext = sum(1 for r in rows if r.get("ext"))
        if n_ext:
            say(f"- ℹ️ {k['label']}: 過去データのない {n_ext}試合は投票率をもとに予想")
        e = snap["state"].get("archive", {}).get(f"{k['round']}|{k['kind']}")
        ok(not (e and e.get("finished")), f"{k['label']}: 結果が出そろった回を表示し続けていない")
    for rv in payload.get("reviews", []):
        s = rv["summary"]
        ok(s["known"] <= s["n"], f"振り返り {rv['kind']} 第{s['round']}回: 結果 {s['known']}/{s['n']}"
           f"{'（最終）' if s['complete'] else '（途中経過）'}")
    ext_in_ledger = [x for x in snap["state"].get("ledger", [])
                     if x.get("home") not in set(snap["res"]["home"]) | set(snap["res"]["away"])]
    ok(not ext_in_ledger, f"学習用の記録に過去データのない試合が混ざっていない（{len(ext_in_ledger)}件）")


def main():
    say(f"# 実データ検証レポート（{pd.Timestamp.now(tz='Asia/Tokyo'):%Y/%m/%d %H:%M}）")
    sys.path.insert(0, str(ROOT))
    try:
        E, IM, LRN, R, U = check_files()
    except Exception:
        ok(False, "ファイルを読み込める:\n```\n" + traceback.format_exc()[-1500:] + "\n```")
        return finish()
    try:
        verify_corrections(E, IM, LRN, R, U)
    except Exception:
        ok(False, "補正の検証が最後まで動く:\n```\n" + traceback.format_exc()[-2000:] + "\n```")
    if os.environ.get("SKIP_PIPELINE") != "1":
        try:
            verify_pipeline(E, U)
        except Exception:
            ok(False, "全体の通し確認が最後まで動く:\n```\n" + traceback.format_exc()[-2000:] + "\n```")
    finish()


def finish():
    say("\n## まとめ")
    say(f"- 問題: {len(FAILS)}件" + "".join(f"\n  - {x.splitlines()[0]}" for x in FAILS))
    say(f"- 注意: {len(WARNS)}件" + "".join(f"\n  - {x}" for x in WARNS))
    say("- 結論: " + ("**問題なし。サイトに反映して大丈夫です。**" if not FAILS else
                     "**問題があります。上の❌を直してから反映してください。**"))
    text = "\n".join(OUT)
    (ROOT / "verify_report.md").write_text(text, encoding="utf-8")
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
