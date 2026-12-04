# -*- coding: utf-8 -*-
"""
取得 → 直前情報の記録 → 振り返り → 学習 → 予想 → 保存   v7.5

更新の種類（v7.5）
  full  : すべて取り直して学習もやり直す（通常は1時間ごと、試合日は3時間ごと＋試合が終わるたび）
  quick : 試合日の15分ごと。投票率・WINNERのオッズ・出場停止・公式の確定結果を取り直し、
          保存済みのモデルで予想と振り返りを更新する（学習はしない。次の full で学習）
v7.4: 取りこぼした回の振り返り・予想と投票率と市場の比較
v7.3: 第1674回の分析からの改善（improve.py）／途中までの回を学習に使わない
v7.2: 試合中の途中スコアを結果として扱わない
v7.1: 表示する回は『予想した回のうち、結果がまだそろっていない一番古い回』
"""
import json
import pickle
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import engine as E
import improve as IM
import learning as LRN
import review as R

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SNAP = DATA / "snapshot.pkl"
META = DATA / "run_meta.json"
SNAP_VER = 5
GRACE_DAYS = 2
MATCH_MINUTES = 150
FINAL_HOUR = 23
FIX_VER = 2
FIX_DAYS = 4
CATCHUP_ROUNDS = 8


def load_snapshot():
    if SNAP.exists():
        try:
            with open(SNAP, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


def load_meta():
    try:
        return json.loads(META.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_meta(mode, state, km=None):
    m = load_meta()
    now = E.now_jst().isoformat()
    m["last_any"] = now
    m["last_mode"] = mode
    if mode == "full":
        m["last_full"] = now
    kos = {k.isoformat() for k in (km or {}).values()}
    for e in state.get("market_hist", {}).values():
        if e.get("ko"):
            kos.add(e["ko"])
    for e in state.get("archive", {}).values():
        for r in e.get("rows", []):
            t = (r.get("time") or "").strip()
            if t and ":" in t:
                kos.add(f"{str(r['date'])[:10]}T{t}:00+09:00")
    today = E.now_jst().date()
    m["kickoffs"] = sorted(k for k in kos if abs((pd.Timestamp(k).date() - today).days) <= 2)
    DATA.mkdir(exist_ok=True)
    META.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")


# =============================================================================
# 試合が終わったかの判定
# =============================================================================
def kickoff_map(state, wm):
    km = {}
    for e in state.get("archive", {}).values():
        for r in e.get("rows", []):
            t = (r.get("time") or "").strip()
            if not t or ":" not in t:
                continue
            try:
                d = pd.Timestamp(r["date"]).date()
                hh, mm = map(int, t.split(":")[:2])
                km[(d, E.to_short(r["home"]), E.to_short(r["away"]))] = datetime(d.year, d.month, d.day, hh, mm, tzinfo=E.JST)
            except Exception:  # noqa
                continue
    for w in wm or []:
        try:
            ko = pd.Timestamp(w["ko"]).to_pydatetime()
            km[(ko.date(), w["hs"], w["as"])] = ko
        except Exception:  # noqa
            continue
    return km


def is_final(d, hs, as_, now, km):
    d = pd.Timestamp(d).date()
    if d < now.date():
        return True
    if d > now.date():
        return False
    ko = km.get((d, hs, as_))
    if ko is not None:
        return now >= ko + timedelta(minutes=MATCH_MINUTES)
    return now.hour >= FINAL_HOUR


def install_final_filter(km, log=print):
    orig = getattr(E, "_orig_fetch_round_result", None) or E.fetch_round_result
    E._orig_fetch_round_result = orig
    hidden = set()

    def wrapped(rnd):
        df = orig(rnd).copy()
        if df.empty:
            return df
        now = E.now_jst()
        for i, r in df.iterrows():
            if pd.isna(r["hg"]) or pd.isna(r["ag"]):
                continue
            if not is_final(r["date"], E.to_short(r["home"]), E.to_short(r["away"]), now, km):
                df.at[i, "hg"] = None
                df.at[i, "ag"] = None
                hidden.add((int(rnd), r["kind"], int(r["no"])))
        return df

    E.fetch_round_result = wrapped
    if hasattr(E, "_RESULT_CACHE"):
        E._RESULT_CACHE.clear()
    return hidden


def drop_unfinished(res, km, log=print):
    now = E.now_jst()
    ok = [is_final(d, h, a, now, km) for d, h, a in res[["date", "home", "away"]].itertuples(index=False)]
    n = len(res) - sum(ok)
    if n:
        log(f"試合中・試合前の {n}試合は結果として使わない（試合終了の目安を過ぎてから確定）")
    return res[ok].reset_index(drop=True)


def undo_premature(state, log=print):
    if state.get("final_fix") == FIX_VER:
        return
    cutoff = (E.now_jst() - timedelta(days=FIX_DAYS)).date().isoformat()
    arch = state.get("archive", {})
    keys = {k for k, e in arch.items() if any(str(r.get("date", ""))[:10] >= cutoff for r in e.get("rows", []))}
    for k in keys:
        arch[k].pop("official", None)
        arch[k].pop("finished", None)
    led = state.get("ledger", [])
    state["ledger"] = [x for x in led if str(x.get("date", ""))[:10] < cutoff]
    vh = state.get("vote_hist", {})
    for r in [r for r, rows in vh.items() if any(str(x.get("date", ""))[:10] >= cutoff for x in rows)]:
        vh.pop(r)
    L = state.get("learning")
    if L:
        rk = {(arch[k]["round"], arch[k]["kind"]) for k in keys}
        L["reviewed"] = [k for k in L.get("reviewed", []) if k not in keys]
        L["track"] = [t for t in L.get("track", []) if (t.get("round"), t.get("kind")) not in rk]
        L["lessons"] = [t for t in L.get("lessons", []) if (t.get("round"), t.get("kind")) not in rk]
        L.setdefault("history", []).append({"at": E.now_jst().strftime("%Y/%m/%d %H:%M"), "round": None, "event": "調整",
                                            "detail": "試合中のスコアを結果として扱っていた不具合を修正。"
                                                      f"{cutoff}以降の試合の振り返り・学習記録を取り消し、試合終了後に作り直します"})
    state["final_fix"] = FIX_VER
    log(f"途中スコアで作られた記録を取り消し: 対象の回 {len(keys)}件・外れの記録 {len(led) - len(state['ledger'])}試合")


# =============================================================================
# 表示する回
# =============================================================================
def _scores_complete(rc, rnd, kind):
    c = rc.get(rnd)
    if c is None or c.empty:
        return False, 0, 0
    g = c[(c["kind"] == kind) & (c["round"] == rnd)]
    if g.empty:
        return False, 0, 0
    known = int((g["hg"].notna() & g["ag"].notna()).sum())
    return known == len(g), known, len(g)


def pin_open_rounds(card, state, rc, log=print):
    today = E.now_jst().date()
    arch = state.get("archive", {})
    shown = {k: int(g["round"].iloc[0]) for k, g in card.groupby("kind")} if len(card) else {}
    kinds = set(shown) | {e["kind"] for e in arch.values()}
    parts = []
    for kind in E.KINDS:
        if kind not in kinds:
            continue
        cur = shown.get(kind)
        cands = sorted((e for e in arch.values() if e["kind"] == kind and (cur is None or e["round"] < cur)
                        and e.get("rows")), key=lambda e: e["round"])
        pinned = None
        for e in cands:
            last = max(pd.Timestamp(r["date"]).date() for r in e["rows"])
            if last < today - timedelta(days=GRACE_DAYS):
                continue
            done, known, n = _scores_complete(rc, e["round"], kind)
            if done:
                continue
            pinned = e
            log(f"{kind}: 第{e['round']}回は結果待ち（確定 {known}/{n or len(e['rows'])}）のため表示を継続"
                + (f"（販売中の第{cur}回は結果がそろってから表示）" if cur else ""))
            break
        if pinned is None:
            if cur is not None:
                parts.append(card[card["kind"] == kind])
            continue
        rows = [{"round": int(pinned["round"]), "kind": kind, "no": int(r["no"]),
                 "date": pd.Timestamp(r["date"]).date(), "time": r.get("time") or "", "stadium": "",
                 "home": r["home"], "away": r["away"], "deadline": pinned.get("deadline")} for r in pinned["rows"]]
        parts.append(pd.DataFrame(rows, columns=E.CARD_COLS))
    if not parts:
        return card
    return pd.concat(parts, ignore_index=True)


# =============================================================================
# 取りこぼした回の振り返り・予想と投票率と市場の比較
# =============================================================================
def catch_up(state, cur, prev_keys, rc, res, reviewed, log=print):
    out = []
    arch = state.get("archive", {})
    for key in sorted(arch, key=lambda k: int(k.split("|")[0])):
        e = arch[key]
        kind, rnd = e["kind"], int(e["round"])
        if key in reviewed or kind not in cur or key == prev_keys.get(kind):
            continue
        if not (cur[kind] - CATCHUP_ROUNDS <= rnd < cur[kind]) or not e.get("rows"):
            continue
        c = rc.get(rnd)
        if c is None or c.empty:
            continue
        g = c[(c["kind"] == kind) & (c["round"] == rnd)]
        if g.empty or not (g["hg"].notna() & g["ag"].notna()).all():
            continue
        try:
            e["official"] = R._official(g)
            e["finished"] = True
            rv = R.review_entry(e, res)
        except Exception:
            log(f"第{rnd}回 {kind} の振り返り（取りこぼし分）で失敗:\n" + traceback.format_exc())
            continue
        if not rv["summary"]["complete"]:
            continue
        n = R.update_ledger(state, {kind: key}, {kind: rv})
        log(f"取りこぼした回を振り返り: 第{rnd}回 {kind}（外れの記録に {n}試合追加）")
        out.append(rv)
    return out


def _ll(p, a):
    return float(-np.log(max(float(p[a]), 1e-9)))


def bench_round(state, kind, rv):
    if kind == "totoGOAL3":
        return None
    rows = [r for r in rv["rows"] if r.get("actual") is not None]
    if not rows:
        return None

    def part(key):
        rr = [r for r in rows if r.get(key)]
        if not rr:
            return None
        return {"n": len(rr), "ll": float(np.mean([_ll(r[key], r["actual"]) for r in rr])),
                "hits": int(sum(int(np.argmax(r[key])) == r["actual"] for r in rr))}
    b = {"model": part("p"), "vote": part("v"), "market": part("m"), "n": len(rows)}
    hist = state.setdefault("bench_hist", {})
    if rv["summary"]["complete"]:
        hist[f"{rv['summary']['round']}|{kind}"] = [{"p": r.get("p"), "v": r.get("v"), "m": r.get("m"),
                                                    "a": r["actual"]} for r in rows]
    if len(hist) > 60:
        for k in sorted(hist, key=lambda k: int(k.split("|")[0]))[: len(hist) - 60]:
            hist.pop(k)
    allr = [r for k, rs in hist.items() if k.split("|", 1)[1] != "totoGOAL3" for r in rs]

    def cum(key):
        rr = [r for r in allr if r.get(key) and r.get("p")]
        if not rr:
            return None
        return {"n": len(rr), "ll": float(np.mean([_ll(r[key], r["a"]) for r in rr])),
                "ll_model": float(np.mean([_ll(r["p"], r["a"]) for r in rr])),
                "hits": int(sum(int(np.argmax(r[key])) == r["a"] for r in rr)),
                "hits_model": int(sum(int(np.argmax(r["p"])) == r["a"] for r in rr))}
    b["cum"] = {"vote": cum("v"), "market": cum("m"), "rounds": len({k.split("|")[0] for k in hist})}
    return b


def bench_text(b):
    if not b or not b.get("model"):
        return ""
    t = f"予想の当てはまり（対数損失・小さいほど良い）: このサイト {b['model']['ll']:.3f}（本命{b['model']['hits']}/{b['model']['n']}）"
    if b.get("vote"):
        t += f"・投票率 {b['vote']['ll']:.3f}（1番人気{b['vote']['hits']}/{b['vote']['n']}）"
    if b.get("market"):
        t += f"・市場 {b['market']['ll']:.3f}（{b['market']['hits']}/{b['market']['n']}）"
    c = (b.get("cum") or {}).get("vote")
    if c and c["n"] >= 20:
        t += (f"。累積{c['n']}試合では このサイト {c['ll_model']:.3f} / 投票率 {c['ll']:.3f} で"
              f"{'このサイトが上回っています' if c['ll_model'] < c['ll'] else '投票率が上回っています（予想の改善が必要）'}")
    return t + "。"


# =============================================================================
# 共通部品
# =============================================================================
def get_votes(card, lg):
    votes = {}
    for kind, g in card.groupby("kind"):
        if kind.startswith("mini"):
            v = IM.fetch_mini_votes(int(g["round"].iloc[0]), kind, len(g), lg)
            if v:
                votes[kind] = v
                lg(f"{kind} 投票率: 取得（mini toto 専用）")
            continue
        n = len(g) * (2 if kind == "totoGOAL3" else 1)
        try:
            votes[kind] = E.fetch_vote_rates(int(g["round"].iloc[0]), kind, n)
            lg(f"{kind} 投票率: {'取得' if votes[kind] else '未公開'}")
        except Exception as e:
            lg(f"{kind} 投票率の取得に失敗: {e}")
    if votes.get("toto"):
        t = card[card["kind"] == "toto"].sort_values("no")
        key = {(E.to_short(h), E.to_short(a)): v for (h, a), v in zip(zip(t["home"], t["away"]), votes["toto"])}
        for kind in ["mini toto-A組", "mini toto-B組"]:
            g = card[card["kind"] == kind].sort_values("no")
            vv = [key.get((E.to_short(h), E.to_short(a))) for h, a in zip(g["home"], g["away"])]
            if kind not in votes and len(g) and all(x is not None for x in vv):
                votes[kind] = vv
    return votes


def get_card(state, rc, prev, errors, lg):
    try:
        card = E.fetch_card(log=lg)
    except Exception as e:
        errors.append(f"対象試合の取得に失敗（前回のデータを表示）: {e}")
        card = prev.get("card")
        if card is None:
            card = pd.DataFrame(columns=E.CARD_COLS)
    try:
        card = pin_open_rounds(card, state, rc, lg)
    except Exception:
        lg("表示する回の判定で失敗（販売中の回を表示）:\n" + traceback.format_exc())
    if card is None or card.empty:
        raise RuntimeError("表示できる回がありません")
    lg("表示する回: " + ", ".join(f"{k} 第{g['round'].iloc[0]}回 {len(g)}試合" for k, g in card.groupby("kind")))
    return card


def do_reviews(state, card, rc, res, reviewed, lg):
    cur = {k: int(g["round"].iloc[0]) for k, g in card.groupby("kind")}
    try:
        prev_keys = R.find_previous(state, cur, rc, res, lg)
    except Exception:
        lg("振り返る回の特定で失敗:\n" + traceback.format_exc())
        prev_keys = {}
    arch = state.get("archive", {})
    reviews, new_reviews = {}, []
    for kind, key in prev_keys.items():
        e = arch[key]
        drift = R.vote_drift(state, e["round"]) if kind == "toto" else None
        try:
            rv = R.review_entry(e, res, drift)
        except Exception:
            lg(f"第{e['round']}回 {kind} の振り返りで失敗:\n" + traceback.format_exc())
            continue
        s = rv["summary"]
        last_d = max(pd.Timestamp(r["date"]).date() for r in e["rows"])
        if s["known"] < s["n"] and (E.now_jst().date() - last_d).days < GRACE_DAYS:
            s["complete"] = False
        reviews[kind] = rv
        lg(f"振り返り {kind} 第{s['round']}回: 結果 {s['known']}/{s['n']} 確定・的中 {s['hits']}"
           f"{'（最終）' if s['complete'] else '（途中経過）'}")
        if s["complete"] and key not in reviewed:
            new_reviews.append(rv)
    try:
        new_reviews += catch_up(state, cur, prev_keys, rc, res, reviewed, lg)
    except Exception:
        lg("取りこぼした回の振り返りで失敗（続行）:\n" + traceback.format_exc())
    for kind, rv in reviews.items():
        try:
            b = bench_round(state, kind, rv)
            if b:
                rv["summary"]["bench"] = b
                txt = bench_text(b)
                if txt:
                    rv["summary"]["summary"] += txt
        except Exception:
            lg("予想と投票率・市場の比較で失敗（続行）:\n" + traceback.format_exc())
    n_led = R.update_ledger(state, prev_keys, reviews)
    lg(f"外れの記録: {len(state.get('ledger', []))}試合（今回追加 {n_led}）")
    return cur, reviews, new_reviews


def predict_and_save(state, card, res, M, L, votes, wm, lg):
    smap = E.susp_map(state.get("susp_hist", []))
    pred = E.Predictor(res, M["poisson"], M["elo"], M["w"], M["base"], M["stacker"], L.get("vote_b", 0.0),
                       L.get("vote_c", 0.0), resid=M.get("resid"), standing=M.get("standing"), susp=smap,
                       market_a=L.get("market_a", 0.0), market_ag=L.get("market_ag", 0.0))
    try:
        n = R.record_market(state, wm, pred)
        lg(f"WINNERオッズの記録: {len(state.get('market_hist', {}))}試合（今回更新 {n}）")
    except Exception:
        lg("WINNERオッズの記録で失敗（続行）:\n" + traceback.format_exc())
    market = {**R.market_saved(state), **R.market_now(wm)}
    analysis = E.analyze_card(card, pred, votes, market)
    nm = sum(1 for k in analysis for r in analysis[k] if r.get("m") is not None or r.get("m_g_h") is not None)
    lg(f"対象試合のうち WINNERのオッズあり: {nm}試合")
    LRN.attach_effects(L, analysis)
    R.archive_current(state, card, analysis, lg)
    R.save_state(state, DATA)
    return analysis


def write_snapshot(snap):
    DATA.mkdir(exist_ok=True)
    tmp = SNAP.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(snap, f)
    tmp.replace(SNAP)


# =============================================================================
# 本体
# =============================================================================
def refresh(force_results=False, password=None, log=print, mode="full"):
    prev = load_snapshot() or {}
    if prev.get("ver") != SNAP_VER:
        prev = {}
    if mode == "quick" and not (prev.get("model") and prev.get("res") is not None and prev.get("improve")):
        log("クイック更新に必要な保存データがないため、フル更新に切り替えます")
        mode = "full"
    logs, errors = [], []

    def lg(m):
        logs.append(f"{E.now_jst():%H:%M:%S} {m}")
        log(m)

    lg(f"更新の種類: {'クイック（投票率・オッズ・結果を反映、学習なし）' if mode == 'quick' else 'フル（取り直し＋学習）'}")
    IM.install(lg)
    state = R.load_state(DATA, password, lg)
    undo_premature(state, lg)
    IM.prepare_learning(state, lg)

    wm = []
    try:
        wm = E.fetch_winner_odds(lg)
    except Exception as e:
        lg(f"WINNERオッズの取得に失敗（市場なしで続行）: {e}")
    km = kickoff_map(state, wm)
    hidden = install_final_filter(km, lg)
    rc = R.ResultCache(lg)

    card = get_card(state, rc, prev, errors, lg)
    km.update(kickoff_map({"archive": {"_": {"rows": [
        {"date": r["date"], "time": r["time"], "home": r["home"], "away": r["away"]} for _, r in card.iterrows()]}}}, []))

    if mode == "quick":
        res = drop_unfinished(prev["res"], km, lg)
        IM.import_state(prev["improve"])
        IM.build_recent(res)
        M = prev["model"]
    else:
        try:
            res = E.fetch_results(DATA / "cache", refresh=force_results, log=lg)
        except Exception as e:
            errors.append(f"試合結果の取得に失敗（前回のデータを使用）: {e}")
            res = prev.get("res")
            if res is None:
                raise
        res = drop_unfinished(E.clean_res(res, log=lg), km, lg)
        IM.fetch_other_schedule(DATA / "cache", lg)
    lg(f"結果データ合計: {len(res)}試合（{res['date'].min():%Y/%m/%d}〜{res['date'].max():%Y/%m/%d}）")

    votes = get_votes(card, lg)
    lag = (E.now_jst().date() - res["date"].max().date()).days
    if lag > 21:
        errors.append(f"試合結果が {res['date'].max():%Y/%m/%d} で止まっています（{lag}日前）。")
    try:
        n = R.record_susp(state, E.fetch_suspensions(lg))
        lg(f"出場停止の記録: {len(state.get('susp_hist', []))}件（今回追加 {n}）")
    except Exception as e:
        lg(f"出場停止の取得に失敗（続行）: {e}")
    R.record_votes(state, card, votes)

    L0 = state.get("learning", {})
    cur, reviews, new_reviews = do_reviews(state, card, rc, res, set(L0.get("reviewed", [])), lg)
    if hidden:
        lg(f"試合中のため結果として扱わなかったスコア: {len(hidden)}試合")

    if mode == "quick":
        L = state.get("learning") or LRN.default_state()
        if new_reviews:
            lg(f"新しく結果がそろった回 {len(new_reviews)}件は、次のフル更新で学習します")
    else:
        lg("学習開始")
        M = E.train(res, hp=L0.get("hp"), log=lg)
        lg(f"モデル設定: {LRN._hp_text(M['hp'])}{'（今回再調整）' if M['retuned'] else ''}")
        if "toto" in cur:
            try:
                R.vote_history(state, cur["toto"], rc, res, M["hp"], M["w"], lg)
            except Exception:
                lg("投票率の学習データ収集で失敗（続行）:\n" + traceback.format_exc())
        L = LRN.update(state, M, new_reviews, log=lg, res=res)
        for f in L.get("findings", [])[:5]:
            lg(f"  診断: {f['text']}（z={f['z']}）")
        lg(f"学習完了 / 採用中の補正: {[E.FEAT_INFO.get(a, (a,))[0] for a in L['active']] or 'なし'}"
           f" / 市場の重み {L['market_a']}（得点 {L['market_ag']}） / 投票率 b={L['vote_b']} c={L['vote_c']}")

    analysis = predict_and_save(state, card, res, M, L, votes, wm, lg)
    try:
        leagues = E.team_leagues(res)
    except Exception as e:
        lg(f"所属リーグの判定に失敗: {e}")
        leagues = prev.get("leagues") or {}
    lg("分析完了")

    snap = {"ver": SNAP_VER, "updated": E.now_jst(), "mode": mode,
            "full_at": E.now_jst() if mode == "full" else prev.get("full_at"),
            "card": card, "res": res, "votes": votes, "model": M,
            "analysis": analysis, "leagues": leagues, "logs": logs, "errors": errors,
            "reviews": reviews, "learning": L, "state": state, "improve": IM.export_state()}
    write_snapshot(snap)
    save_meta(mode, state, km)
    return snap


if __name__ == "__main__":
    import os
    import sys
    s = refresh(force_results="--refresh" in sys.argv, password=os.environ.get("SITE_PASSWORD"),
                mode=os.environ.get("RUN_MODE", "full"))
    print("更新完了:", s["updated"], "エラー:", s["errors"] or "なし")
