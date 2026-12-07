# -*- coding: utf-8 -*-
"""
toto予想サイトの更新（取得 → 振り返り → 学習 → 予想 → サイト出力）   v8.2

GitHub Actions から `python updater.py` で実行する。
  必要な環境変数: SITE_PASSWORD
  RUN_MODE      : full（既定）/ quick（試合日のこまめな更新）
  FORCE_REFRESH : 1 なら過去の試合結果を全シーズン取り直す

v8.2: build_site.py（サイト出力）と benchmark.py（実力の測定）をこのファイルに集約
  ・実力の測定は、手動ツールをやめ、フル更新のたびに自動で累積集計する（実力スコア）。
    シミュレーションでは toto対象試合（1回13試合）だけでは40回分でも差を見分けられる確率が33%しかなく、
    Ｊリーグ全試合（WINNERの記録）で約2,000試合が必要だったため、全試合の記録を主に使い、
    試合数が足りないうちは「判定保留」と表示する。
  ・不具合修正: 過去データのない試合（海外など）が、振り返りの比較と学習用の記録に混ざっていた
v8.1: 発表されている回をすべて予想する（同時に販売中の回・海外の回を含む）
"""
import json
import math
import os
import pickle
import shutil
import sys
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
OUT = ROOT / "public"
SNAP = DATA / "snapshot.pkl"
META = DATA / "run_meta.json"
SNAP_VER = 6
GRACE_DAYS = 2
MATCH_MINUTES = 150
FINAL_HOUR = 23
FIX_VER = 2
FIX_DAYS = 4
CATCHUP_ROUNDS = 8
PROBE_BACK, PROBE_AHEAD = 3, 4
EXT_SHRINK = 0.2
BASE3 = np.array([0.42, 0.26, 0.32])
BASE4 = np.array([0.27, 0.35, 0.23, 0.15])
SCORE_MIN = 2000          # 実力スコアで「判定」を出すのに必要な試合数（シミュレーションで決めた目安）
SHORT = {"toto": "toto", "mini toto-A組": "mini A", "mini toto-B組": "mini B", "totoGOAL3": "GOAL3"}


# =============================================================================
# 保存データ
# =============================================================================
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


def write_snapshot(snap):
    DATA.mkdir(exist_ok=True)
    tmp = SNAP.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(snap, f)
    tmp.replace(SNAP)


# =============================================================================
# 試合が終わったかの判定（途中スコアを結果として扱わない）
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
    state["final_fix"] = FIX_VER
    log(f"途中スコアで作られた記録を取り消し: 対象の回 {len(keys)}件・外れの記録 {len(led) - len(state['ledger'])}試合")


def prune_ledger(state, res, log=print):
    """v8.2: 過去データのないチーム（海外など）の試合を、学習用の記録から外す"""
    teams = set(res["home"]) | set(res["away"])
    led = state.get("ledger", [])
    keep = [x for x in led if x.get("home") in teams and x.get("away") in teams]
    if len(keep) < len(led):
        log(f"学習用の記録から、過去データのない試合 {len(led) - len(keep)}試合を除外")
    state["ledger"] = keep


# =============================================================================
# 表示する回（発表されている回をすべて）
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


def discover_rounds(base, log=print):
    today = E.now_jst().date()
    parts = [base] if base is not None and len(base) else []
    have = set(int(r) for r in base["round"].unique()) if parts else set()
    if not have:
        return base
    lo, hi = min(have) - PROBE_BACK, max(have) + PROBE_AHEAD
    misses = 0
    for r in range(lo, hi + 1):
        if r in have:
            misses = 0
            continue
        try:
            sub = E.fetch_card(round_no=r, log=lambda m: None)
        except Exception:
            sub = None
        if sub is None or sub.empty:
            if r > max(have):
                misses += 1
                if misses >= 2:
                    break
            continue
        misses = 0
        sub = sub[sub["round"] == r]
        if len(sub) and max(sub["date"]) >= today:
            parts.append(sub)
            have.add(r)
            log(f"第{r}回を追加（{', '.join(sorted(sub['kind'].unique()))}・最終試合日 {max(sub['date']):%m/%d}）")
    card = pd.concat(parts, ignore_index=True).drop_duplicates(["round", "kind", "no"])
    return card.sort_values(["round", "kind", "no"]).reset_index(drop=True)


def pin_open_rounds(card, state, rc, log=print):
    today = E.now_jst().date()
    arch = state.get("archive", {})
    shown = {(int(r), k) for r, k in card[["round", "kind"]].drop_duplicates().itertuples(index=False)}
    parts = [card]
    for key, e in sorted(arch.items(), key=lambda x: int(x[0].split("|")[0])):
        kind, rnd = e.get("kind"), int(e.get("round", 0))
        if (rnd, kind) in shown or not e.get("rows"):
            continue
        last = max(pd.Timestamp(r["date"]).date() for r in e["rows"])
        if last < today - timedelta(days=GRACE_DAYS) or last > today + timedelta(days=14):
            continue
        done, known, n = _scores_complete(rc, rnd, kind)
        if done:
            continue
        log(f"{kind}: 第{rnd}回は結果待ち（確定 {known}/{n or len(e['rows'])}）のため表示を継続")
        parts.append(pd.DataFrame([{"round": rnd, "kind": kind, "no": int(r["no"]),
                                    "date": pd.Timestamp(r["date"]).date(), "time": r.get("time") or "", "stadium": "",
                                    "home": r["home"], "away": r["away"], "deadline": e.get("deadline")}
                                   for r in e["rows"]], columns=E.CARD_COLS))
    return pd.concat(parts, ignore_index=True).drop_duplicates(["round", "kind", "no"]).reset_index(drop=True)


def get_card(state, rc, prev, errors, lg):
    try:
        base = E.fetch_card(log=lg)
    except Exception as e:
        errors.append(f"対象試合の取得に失敗（前回のデータを表示）: {e}")
        base = prev.get("card")
        if base is None:
            base = pd.DataFrame(columns=E.CARD_COLS)
    card = base
    try:
        card = discover_rounds(base, lg)
    except Exception:
        lg("ほかの回の取得で失敗（続行）:\n" + traceback.format_exc())
    try:
        card = pin_open_rounds(card, state, rc, lg)
    except Exception:
        lg("結果待ちの回の判定で失敗（続行）:\n" + traceback.format_exc())
    if card is None or card.empty:
        raise RuntimeError("表示できる回がありません")
    lg("表示する回: " + ", ".join(f"{k} 第{r}回 {len(g)}試合" for (r, k), g in card.groupby(["round", "kind"])))
    return card


def rounds_of(card):
    return sorted(int(r) for r in card["round"].unique())


# =============================================================================
# 投票率・データのない試合
# =============================================================================
def get_votes(sub, lg):
    votes = {}
    for kind, g in sub.groupby("kind"):
        rnd = int(g["round"].iloc[0])
        if kind.startswith("mini"):
            v = IM.fetch_mini_votes(rnd, kind, len(g), lg)
            if v:
                votes[kind] = v
                lg(f"第{rnd}回 {kind} 投票率: 取得（mini toto 専用）")
            continue
        n = len(g) * (2 if kind == "totoGOAL3" else 1)
        try:
            votes[kind] = E.fetch_vote_rates(rnd, kind, n)
            lg(f"第{rnd}回 {kind} 投票率: {'取得' if votes[kind] else '未公開'}")
        except Exception as e:
            lg(f"第{rnd}回 {kind} 投票率の取得に失敗: {e}")
    if votes.get("toto"):
        t = sub[sub["kind"] == "toto"].sort_values("no")
        key = {(E.to_short(h), E.to_short(a)): v for (h, a), v in zip(zip(t["home"], t["away"]), votes["toto"])}
        for kind in ["mini toto-A組", "mini toto-B組"]:
            g = sub[sub["kind"] == kind].sort_values("no")
            vv = [key.get((E.to_short(h), E.to_short(a))) for h, a in zip(g["home"], g["away"])]
            if kind not in votes and len(g) and all(x is not None for x in vv):
                votes[kind] = vv
    return votes


def _shrink(v, base):
    q = (1 - EXT_SHRINK) * np.asarray(v, float) + EXT_SHRINK * base
    return q / q.sum()


def ext_fallback(analysis):
    """両チームとも過去データがない試合は、投票率をもとにした予想に置き換える（学習には使わない）"""
    n = 0
    for kind, rows in analysis.items():
        for r in rows:
            if r.get("known") or r.get("p_poi") is not None or r.get("p_elo") is not None:
                continue
            r["ext"] = True
            r["reasons"] = []
            r["p_base"] = None
            r["F"] = {}
            if kind == "totoGOAL3":
                if r.get("v_h") is not None and r.get("v_a") is not None:
                    r["g_h"], r["g_a"] = _shrink(r["v_h"], BASE4), _shrink(r["v_a"], BASE4)
                    r["note"] = "過去データのない試合のため、投票率をもとに予想"
                    n += 1
                else:
                    r["note"] = "過去データのない試合で投票率もまだないため、平均的な確率"
            else:
                if r.get("v") is not None:
                    r["p"] = _shrink(r["v"], BASE3)
                    r["p_model"] = r["p"]
                    r["note"] = "過去データのない試合（海外など）のため、投票率をもとに予想"
                    n += 1
                else:
                    r["note"] = "過去データのない試合で投票率もまだないため、平均的な確率"
    return n


# =============================================================================
# 振り返り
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


def bench_round(kind, rv, entry):
    """1回分の比較（このサイト・投票率・市場）。過去データのない試合は除く（このサイトの予想ではないため）"""
    if kind == "totoGOAL3":
        return None
    arows = (entry or {}).get("rows", [])
    rows = [r for i, r in enumerate(rv["rows"]) if r.get("actual") is not None
            and not (i < len(arows) and arows[i].get("p_base") is None)]
    if not rows:
        return None

    def part(key):
        rr = [r for r in rows if r.get(key)]
        if not rr:
            return None
        return {"n": len(rr), "ll": float(np.mean([_ll(r[key], r["actual"]) for r in rr])),
                "hits": int(sum(int(np.argmax(r[key])) == r["actual"] for r in rr))}
    return {"model": part("p"), "vote": part("v"), "market": part("m"), "n": len(rows)}


def bench_text(b):
    if not b or not b.get("model"):
        return ""
    t = f"このサイト 対数損失{b['model']['ll']:.3f}・本命{b['model']['hits']}/{b['model']['n']}"
    if b.get("vote"):
        t += f" ／ 投票率 {b['vote']['ll']:.3f}・{b['vote']['hits']}/{b['vote']['n']}"
    if b.get("market"):
        t += f" ／ 市場 {b['market']['ll']:.3f}・{b['market']['hits']}/{b['market']['n']}"
    return f"（{t}。1回分の比較は偶然の差が大きいので、実力は『精度・学習』の実力スコアで判断）"


def do_reviews(state, card, rc, res, reviewed, lg):
    cur = card.groupby("kind")["round"].min().astype(int).to_dict()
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
        try:
            b = bench_round(kind, rv, e)
            if b:
                s["bench"] = b
                s["summary"] += bench_text(b)
        except Exception:
            lg("1回分の比較で失敗（続行）:\n" + traceback.format_exc())
        reviews[kind] = rv
        lg(f"振り返り {kind} 第{s['round']}回: 結果 {s['known']}/{s['n']} 確定・的中 {s['hits']}"
           f"{'（最終）' if s['complete'] else '（途中経過）'}")
        if s["complete"] and key not in reviewed:
            new_reviews.append(rv)
    try:
        new_reviews += catch_up(state, cur, prev_keys, rc, res, reviewed, lg)
    except Exception:
        lg("取りこぼした回の振り返りで失敗（続行）:\n" + traceback.format_exc())
    n_led = R.update_ledger(state, prev_keys, reviews)
    lg(f"外れの記録: {len(state.get('ledger', []))}試合（今回追加 {n_led}）")
    return cur, reviews, new_reviews


# =============================================================================
# v8.2: 実力スコア（旧 benchmark.py を自動の累積集計に）
# =============================================================================
def _norm3(x):
    x = np.clip(np.asarray(x, float), 1e-6, None)
    return x / x.sum(-1, keepdims=True)


def _llv(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1))


def _paired(a, b, groups, n=2000, seed=0):
    d = a - b
    ug, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, d)
    cnt = np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ug), size=(n, len(ug)))
    m = sums[pick].sum(1) / cnt[pick].sum(1)
    return float(d.mean()), float((m > 0).mean())


def _compare(rows, a, b, gkey):
    rr = [r for r in rows if r.get(a) and r.get(b)]
    if not rr:
        return None
    y = np.array([r["y"] for r in rr])
    g = np.array([r[gkey] for r in rr])
    la, lb = _llv(_norm3([r[a] for r in rr]), y), _llv(_norm3([r[b] for r in rr]), y)
    d, p = _paired(la, lb, g)
    need = SCORE_MIN
    verdict = ("判定保留（試合数不足）" if len(rr) < need else
               "相手が上" if p >= 0.95 else "このサイトが上" if p <= 0.05 else "差ははっきりしない")
    return {"n": len(rr), "ll_a": float(la.mean()), "ll_b": float(lb.mean()), "diff": d, "p_b_better": p,
            "verdict": verdict, "need": need}


def scorecard(state, res, log=print):
    """
    先読みのない記録だけで、このサイトの予想を投票率・市場と比べる（累積）
      ・Ｊリーグ全試合: WINNERの記録（その時点のこのサイトの予想・市場の直前）… 主な判断材料
      ・toto対象試合  : 締切時点の予想（最終予想・補正前・投票率）… 試合数が少ないので参考
    """
    rmap = {}
    for h, a, d, hg, ag in res[["home", "away", "date", "hg", "ag"]].itertuples(index=False):
        rmap[(pd.Timestamp(d).strftime("%Y-%m-%d"), h, a)] = 0 if hg > ag else 1 if hg == ag else 2
    mk = []
    for e in (state.get("market_hist") or {}).values():
        if not e.get("p") or not e.get("m"):
            continue
        d0 = pd.Timestamp(e["date"])
        y = None
        for off in (0, -1, 1):
            y = rmap.get(((d0 + pd.Timedelta(days=off)).strftime("%Y-%m-%d"), e["hs"], e["as"]))
            if y is not None:
                break
        if y is not None:
            mk.append({"y": y, "day": d0.strftime("%Y-%m-%d"), "site": e["p"], "market": e["m"],
                       "market0": e.get("m_first")})
    led = [{"y": int(x["a"]), "round": int(x["round"]), "site": x.get("p"), "base": x.get("p_base"),
            "vote": x.get("v")} for x in state.get("ledger", [])
           if x.get("real") and x.get("kind") == "toto" and x.get("a") is not None]
    sc = {"market": _compare(mk, "site", "market", "day"),
          "market0": _compare(mk, "site", "market0", "day"),
          "vote": _compare(led, "site", "vote", "round"),
          "base": _compare(led, "base", "site", "round"),
          "n_market": len(mk), "n_toto": len(led), "need": SCORE_MIN,
          "at": E.now_jst().strftime("%Y/%m/%d %H:%M")}
    for k, label in (("market", "このサイト vs 市場（直前）"), ("vote", "このサイト vs 投票率"),
                     ("base", "補正前 vs 補正後")):
        c = sc.get(k)
        if c:
            log(f"実力スコア {label}: {c['n']}試合・対数損失 {c['ll_a']:.4f} vs {c['ll_b']:.4f}・"
                f"{c['verdict'].replace('相手', '後者').replace('このサイト', '前者')}")
    return sc


def scorecard_text(sc):
    if not sc:
        return "実力スコアはまだありません"
    out = []
    c = sc.get("market")
    if c:
        out.append(f"Ｊリーグ全{c['n']}試合（WINNERの記録）: このサイト {c['ll_a']:.3f} / 市場 {c['ll_b']:.3f} → {c['verdict']}"
                   + (f"（判定まで あと{max(c['need'] - c['n'], 0)}試合）" if c["n"] < c["need"] else ""))
    c = sc.get("vote")
    if c:
        out.append(f"toto対象{c['n']}試合（参考）: このサイト {c['ll_a']:.3f} / 投票率 {c['ll_b']:.3f}")
    c = sc.get("base")
    if c:
        out.append(f"補正の効果（参考）: 補正前 {c['ll_a']:.3f} → 最終 {c['ll_b']:.3f}")
    return "／".join(out) if out else "記録がまだ足りません"


# =============================================================================
# 予想
# =============================================================================
def predict_and_save(state, card, res, M, L, votes_by_round, wm, lg):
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
    analysis, first = {}, None
    for rnd in rounds_of(card):
        sub = card[card["round"] == rnd]
        a = E.analyze_card(sub, pred, votes_by_round.get(rnd, {}), market)
        ne = ext_fallback(a)
        if ne:
            lg(f"第{rnd}回: 過去データのない {ne}試合は投票率をもとに予想")
        R.archive_current(state, sub, a, lg)
        for kind, rows in a.items():
            analysis[f"{rnd}|{kind}"] = rows
        if first is None:
            first = a
    if first:
        LRN.attach_effects(L, first)
    R.save_state(state, DATA)
    return analysis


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

    votes_by_round = {}
    for rnd in rounds_of(card):
        sub = card[card["round"] == rnd]
        votes_by_round[rnd] = get_votes(sub, lg)
        R.record_votes(state, sub, votes_by_round[rnd])
    lag = (E.now_jst().date() - res["date"].max().date()).days
    if lag > 21:
        errors.append(f"試合結果が {res['date'].max():%Y/%m/%d} で止まっています（{lag}日前）。")
    try:
        n = R.record_susp(state, E.fetch_suspensions(lg))
        lg(f"出場停止の記録: {len(state.get('susp_hist', []))}件（今回追加 {n}）")
    except Exception as e:
        lg(f"出場停止の取得に失敗（続行）: {e}")

    L0 = state.get("learning", {})
    cur, reviews, new_reviews = do_reviews(state, card, rc, res, set(L0.get("reviewed", [])), lg)
    prune_ledger(state, res, lg)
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
        lg(f"学習完了 / 採用中の補正: {[E.FEAT_INFO.get(a, (a,))[0] for a in L['active']] or 'なし'}")
        try:
            sc = scorecard(state, res, lg)
            L["scorecard"] = sc
            if new_reviews:                      # 回の結果がそろったときだけ学習の記録に残す
                L.setdefault("history", []).append({"at": sc["at"], "round": None, "event": "実力スコア",
                                                    "detail": scorecard_text(sc)})
        except Exception:
            lg("実力スコアの集計で失敗（続行）:\n" + traceback.format_exc())

    analysis = predict_and_save(state, card, res, M, L, votes_by_round, wm, lg)
    try:
        leagues = E.team_leagues(res)
    except Exception as e:
        lg(f"所属リーグの判定に失敗: {e}")
        leagues = prev.get("leagues") or {}
    lg("分析完了")

    snap = {"ver": SNAP_VER, "updated": E.now_jst(), "mode": mode,
            "full_at": E.now_jst() if mode == "full" else prev.get("full_at"),
            "card": card, "res": res, "votes": votes_by_round, "model": M,
            "analysis": analysis, "leagues": leagues, "logs": logs, "errors": errors,
            "reviews": reviews, "learning": L, "state": state, "improve": IM.export_state()}
    write_snapshot(snap)
    save_meta(mode, state, km)
    return snap


# =============================================================================
# サイト出力（旧 build_site.py）
# =============================================================================
def _f(x, nd=4):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_f(v, nd) for v in x]
    try:
        x = float(x)
    except Exception:
        return None
    return None if math.isnan(x) else round(x, nd)


def _form(fm):
    fm = fm or {}
    return {"marks": fm.get("marks", ""), "gf": int(fm.get("gf", 0)), "ga": int(fm.get("ga", 0)), "pts": int(fm.get("pts", 0))}


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_plain(v) for v in o.tolist()]
    if isinstance(o, np.floating):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return o


def _reasons(rs):
    return [{"name": E.FEAT_INFO.get(fk, (fk,))[0], "d": [round(float(x) * 100, 1) for x in d]} for fk, d in rs or []]


def _stand(s):
    if not s:
        return None
    return {"rank": s.get("rank"), "n": s.get("n"), "stake": s.get("stake"), "prog": _f(s.get("prog"), 2)}


def to_payload(snap):
    f = _f
    M, A, card, res = snap["model"], snap["analysis"], snap["card"], snap["res"]
    leagues = snap.get("leagues") or {}
    L = snap["learning"]
    if not IM.RECENT:
        IM.build_recent(res)

    recent = res[res["date"] >= res["date"].max() - np.timedelta64(200, "D")]
    active = set(recent["home"]) | set(recent["away"])
    rt = M["poisson"].ratings()
    rt["elo"] = rt["チーム"].map(M["elo"].r)
    rt["lg"] = rt["チーム"].map(leagues).fillna("-")
    rt["resid"] = rt["チーム"].map(M.get("resid", {})).fillna(0.0)
    rt = rt[rt["チーム"].isin(active)].sort_values("elo", ascending=False)
    rt["rank"] = rt.groupby("lg").cumcount() + 1
    rank = dict(zip(rt["チーム"], zip(rt["lg"], rt["rank"])))
    ratings = []
    for _, r in rt.iterrows():
        st = IM.recent_stats(r["チーム"])
        ratings.append({"team": r["チーム"], "lg": r["lg"], "rank": int(r["rank"]), "att": f(r["攻撃力"], 2),
                        "def": f(r["守備力(失点倍率)"], 2), "elo": f(r["elo"], 0), "resid": f(r["resid"], 2),
                        "gf5": st["gf5"], "ga5": st["ga5"], "n5": st["n5"], "gf10": st["gf10"], "ga10": st["ga10"],
                        "rec": IM.recent_of(r["チーム"], None, 5)})

    def tinfo(short):
        lg, rk = rank.get(short, ("", None))
        return {"lg": lg, "rank": int(rk) if rk is not None else None}

    order = {k: i for i, k in enumerate(E.KINDS)}
    keys = sorted(A.keys(), key=lambda k: (order.get(k.split("|", 1)[1], 9), int(k.split("|")[0])))
    n_rounds = len({k.split("|")[0] for k in keys})
    kinds = []
    for key in keys:
        rnd, kind = int(key.split("|")[0]), key.split("|", 1)[1]
        g = card[(card["kind"] == kind) & (card["round"] == rnd)]
        rows = []
        for r in A[key]:
            lam = r.get("lam") or (None, None)
            F = r.get("F") or {}
            d = {"no": r["no"], "date": r["date"].strftime("%m/%d"), "dow": "月火水木金土日"[r["date"].weekday()],
                 "time": r.get("time", ""), "home": r["home"], "away": r["away"],
                 "ti_h": tinfo(r["hs"]), "ti_a": tinfo(r["as"]),
                 "p": f(r["p"]), "p_base": f(r.get("p_base")), "p_model": f(r.get("p_model")), "v": f(r.get("v")),
                 "m": f(r.get("m")), "div": f(r.get("div"), 3), "market_used": bool(r.get("market_used")),
                 "ext": bool(r.get("ext")),
                 "lam": f(lam, 2) if lam[0] is not None else None,
                 "scores": [[i, j, f(p, 3)] for i, j, p in r.get("scores", [])],
                 "p_poi": f(r.get("p_poi")), "p_elo": f(r.get("p_elo")),
                 "elo_h": f(r.get("elo_h"), 0), "elo_a": f(r.get("elo_a"), 0),
                 "form_h": _form(r.get("form_h")), "form_a": _form(r.get("form_a")),
                 "rest_h": r.get("rest_h"), "rest_a": r.get("rest_a"), "h2h": r.get("h2h", ""), "note": r.get("note", ""),
                 "reasons": _reasons(r.get("reasons")), "st_h": _stand(r.get("stand_h")), "st_a": _stand(r.get("stand_a")),
                 "resid_h": f(F.get("resid_h"), 2), "resid_a": f(F.get("resid_a"), 2),
                 "gform_h": f(F.get("gform_h"), 2), "gform_a": f(F.get("gform_a"), 2),
                 "venue_h": f(F.get("venue_h"), 2), "venue_a": f(F.get("venue_a"), 2),
                 "susp_h": int(F.get("susp_h") or 0), "susp_a": int(F.get("susp_a") or 0),
                 "rec_h": IM.recent_of(r["hs"], r["date"], 5), "rec_a": IM.recent_of(r["as"], r["date"], 5),
                 "gs_h": IM.recent_stats(r["hs"], r["date"]), "gs_a": IM.recent_stats(r["as"], r["date"])}
            if kind == "totoGOAL3":
                d.update({"g_h": f(r["g_h"]), "g_a": f(r["g_a"]), "v_h": f(r.get("v_h")), "v_a": f(r.get("v_a")),
                          "m_g_h": f(r.get("m_g_h")), "m_g_a": f(r.get("m_g_a"))})
            rows.append(d)
        dl = g["deadline"].dropna().iloc[0] if len(g) and g["deadline"].notna().any() else None
        label = f"{SHORT.get(kind, kind)} {rnd}" if n_rounds > 1 else SHORT.get(kind, kind)
        kinds.append({"kind": kind, "round": rnd, "deadline": dl, "rows": rows, "label": label})

    reviews = []
    for kind in E.KINDS:
        rv = snap.get("reviews", {}).get(kind)
        if rv:
            reviews.append({"kind": kind, "summary": rv["summary"],
                            "rows": [{k: (f(v) if k in ("p", "v", "m", "drift") and v is not None else v)
                                      for k, v in r.items()} for r in rv["rows"]]})

    feats = []
    for k, (name, desc) in E.FEAT_INFO.items():
        st = "採用中" if k in L["active"] else "検証済み・見送り" if k in L["scores"] else "検証待ち"
        if k == "market" and L.get("market_n", 0) < LRN.MARKET_MIN and k not in L["active"]:
            st = "記録中"
        feats.append({"key": k, "name": name, "desc": desc, "status": st, "gain": L["scores"].get(k),
                      "since": L["adopted_at"].get(k)})
    # 実力スコアは『診断』の先頭に出す（index.html を変えずに表示するため）
    findings = list(L.get("findings", []))
    sc = L.get("scorecard")
    if sc:
        c = sc.get("market") or {}
        level = {"相手が上": "確定", "このサイトが上": "問題なし"}.get(c.get("verdict"), "監視中")
        findings.insert(0, {"text": "実力スコア: " + scorecard_text(sc), "level": level})
    learning = {"features": feats, "history": L["history"][-40:][::-1], "track": L["track"][-30:],
                "vote": {"b": L["vote_b"], "c": L.get("vote_c", 0.0), "n": L["vote_n"], "need": LRN.VOTE_MIN},
                "market": {"a": L.get("market_a", 0.0), "ag": L.get("market_ag", 0.0), "n": L.get("market_n", 0),
                           "rec": L.get("market_rec", 0), "need": LRN.MARKET_MIN, "eval": L.get("market_eval")},
                "susp_n": L.get("susp_n", 0),
                "params": {k: round(v, 3) for k, v in M["stacker"].params().items()}, "hp": L.get("hp"),
                "findings": findings, "findings_after": L.get("findings_after", []),
                "lessons": L.get("lessons", [])[-6:][::-1], "tag_info": R.TAG_INFO, "scorecard": sc,
                "ledger_n": len(snap["state"].get("ledger", [])),
                "ledger_real": sum(1 for x in snap["state"].get("ledger", []) if x.get("real"))}

    s, e, n = M["test_period"]
    last = res["date"].max()
    by_month = res.assign(y=res["date"].dt.to_period("M").astype(str)).groupby("y").size()
    return _plain({"updated": snap["updated"].isoformat(), "mode": snap.get("mode", "full"),
                   "full_at": snap.get("full_at"), "errors": snap["errors"], "logs": snap["logs"],
                   "kinds": kinds, "reviews": reviews, "learning": learning, "diverge": E.DIVERGE_FLAG,
                   "backtest": [{k: (f(v) if k != "name" else v) for k, v in b.items()} for b in M["backtest"]],
                   "by_tier": {k: {kk: f(vv) for kk, vv in v.items()} for k, v in M.get("by_tier", {}).items()},
                   "calib": [{**c, "pred": f(c["pred"]), "act": f(c["act"])} for c in M["calib"]], "ratings": ratings,
                   "test": f"{s:%Y/%m/%d}〜{e:%Y/%m/%d}の{n}試合",
                   "n_res": len(res), "res_from": f"{res['date'].min():%Y/%m/%d}", "res_to": f"{last:%Y/%m/%d}",
                   "lag": (E.now_jst().date() - last.date()).days,
                   "monthly": [[k, int(v)] for k, v in by_month.tail(18).items()],
                   "home_adv": f(math.exp(M["poisson"].home_adv), 2), "w_poi": f(M["w"], 2)})


def patch_html(html):
    """タブの表示名を『種類＋回』にする"""
    return html.replace('${k.kind.replace("mini toto-", "mini ")}</button>',
                        '${k.label || k.kind.replace("mini toto-", "mini ")}</button>')


def check_files():
    probs = []
    for fn in ["engine.py", "review.py", "learning.py", "improve.py", "guard.py", "should_run.py", "web/index.html"]:
        if not (ROOT / fn).exists():
            probs.append(f"{fn} がありません")
    if not hasattr(IM, "recent_stats"):
        probs.append("improve.py が古い版のままです")
    if not hasattr(E, "parse_winner_odds"):
        probs.append("engine.py が古い版のままです（v7 が必要）")
    if not hasattr(R, "record_market"):
        probs.append("review.py が古い版のままです（v7 が必要）")
    if not hasattr(LRN, "fit_market"):
        probs.append("learning.py が古い版のままです（v7 が必要）")
    if probs:
        print("=" * 60 + "\n[ファイルの確認でエラー] 次のファイルを GitHub で差し替えてください\n" + "=" * 60)
        for p in probs:
            print(" - " + p)
        raise SystemExit(1)


def main():
    check_files()
    pw = os.environ.get("SITE_PASSWORD")
    if not pw:
        raise SystemExit("環境変数 SITE_PASSWORD が設定されていません（GitHub の Secrets に登録してください）")
    mode = os.environ.get("RUN_MODE", "full")
    try:
        snap = refresh(force_results=os.environ.get("FORCE_REFRESH") == "1" or "--refresh" in sys.argv,
                       password=pw, mode=mode)
    except Exception as e:
        print("=" * 60, "\n[更新処理でエラー] 以下が本当の原因です\n", "=" * 60, flush=True)
        traceback.print_exc()
        snap = load_snapshot()
        if snap is None or snap.get("ver") != SNAP_VER:
            raise SystemExit("前回の互換データがないため停止します（上のエラーを確認してください）")
        snap["errors"] = snap.get("errors", []) + [f"今回の更新に失敗したため前回のデータを表示: {type(e).__name__}: {e}"]
    payload = to_payload(snap)
    OUT.mkdir(exist_ok=True)
    (OUT / "data.json").write_text(json.dumps(R.encrypt(payload, pw)), encoding="utf-8")
    (OUT / "state.json").write_text(json.dumps(R.encrypt(snap["state"], pw)), encoding="utf-8")
    src = ROOT / "web" / "index.html"
    if src.exists():
        (OUT / "index.html").write_text(patch_html(src.read_text(encoding="utf-8")), encoding="utf-8")
    for fn in ["manifest.webmanifest", "icon.svg"]:
        p = ROOT / "web" / fn
        if p.exists():
            shutil.copy(p, OUT / fn)
    (OUT / ".nojekyll").write_text("")
    (OUT / "config.json").write_text(json.dumps({"repo": os.environ.get("GITHUB_REPOSITORY", "")}), encoding="utf-8")
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a", encoding="utf-8") as fh:
            fh.write(f"### 更新（{payload['mode']}）\n- 表示する回: {', '.join(k['label'] for k in payload['kinds'])}\n"
                     f"- 実力スコア: {scorecard_text((snap['learning'] or {}).get('scorecard'))}\n")
    print("サイト生成完了:", payload["updated"], f"（{payload['mode']}）",
          "表示する回:", [k["label"] for k in payload["kinds"]], "エラー:", payload["errors"] or "なし")


if __name__ == "__main__":
    main()
