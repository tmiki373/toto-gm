# -*- coding: utf-8 -*-
"""
予想モデルの改善（engine.py / review.py / learning.py は変更せずに適用）   v8

v8: 補正の選び方を変更（guard.py）。検討要素はここで計算するが、使うかどうかは guard.py が
    『いま使っているモデルより確かに良い』と示されたときだけ決める（改悪を防ぐ）

v7.3〜v7.6 で追加した検討要素・情報
  ・休養日数に ACL・天皇杯などの試合を反映
  ・平日開催の補正（引き分け・ホーム有利）
  ・mini toto の投票率を mini toto 自身のページから取得
  ・ホーム・アウェイ別の得意不得意
  ・得点・失点の調子、直近の得点環境
  ・各チームの直近の得点・失点（表示用）
  ・終盤の引き分け、格下ホームの粘り、投票の直前の偏り
"""
import copy
import re
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd

import engine as E

OTHER_RE = "ACL|AFC|アジア|天皇杯|クラブワールド|スーパーカップ|チャンピオンズ"
MINI_COMMODITY = {"mini toto-A組": "06", "mini toto-B組": "07"}
NEW_FEATS = ["midweek_draw", "midweek_home", "venue_diff", "goal_form_diff", "recent_low",
             "late_draw", "home_dog", "vote_shift"]
VENUE_DECAY, VENUE_PRIOR = 0.93, 6.0
GOAL_DECAY, GOAL_PRIOR = 0.85, 3.0
LATE_PROG = 0.85

HOLIDAYS = {
    "2025-01-01", "2025-01-13", "2025-02-11", "2025-02-23", "2025-02-24", "2025-03-20", "2025-04-29",
    "2025-05-03", "2025-05-04", "2025-05-05", "2025-05-06", "2025-07-21", "2025-08-11", "2025-09-15",
    "2025-09-23", "2025-10-13", "2025-11-03", "2025-11-23", "2025-11-24",
    "2026-01-01", "2026-01-12", "2026-02-11", "2026-02-23", "2026-03-20", "2026-04-29", "2026-05-03",
    "2026-05-04", "2026-05-05", "2026-05-06", "2026-07-20", "2026-08-11", "2026-09-21", "2026-09-22",
    "2026-09-23", "2026-10-12", "2026-11-03", "2026-11-23",
    "2027-01-01", "2027-01-11", "2027-02-11", "2027-02-23", "2027-03-21", "2027-03-22", "2027-04-29",
    "2027-05-03", "2027-05-04", "2027-05-05", "2027-07-19", "2027-08-11", "2027-09-20", "2027-09-23",
    "2027-10-11", "2027-11-03", "2027-11-23",
}

SCHED = {}
VENUE = {"h": {}, "a": {}, "asof": None}
GOALF = {"att": {}, "def": {}, "asof": None}
RECENT = {}
VSHIFT = {}


def is_midweek(d):
    d = pd.Timestamp(d)
    return float(d.weekday() < 5 and d.strftime("%Y-%m-%d") not in HOLIDAYS)


def export_state():
    return copy.deepcopy({"SCHED": SCHED, "VENUE": VENUE, "GOALF": GOALF})


def import_state(d):
    if not d:
        return
    SCHED.clear(); SCHED.update(d.get("SCHED", {}))
    VENUE.update(d.get("VENUE", {}))
    GOALF.update(d.get("GOALF", {}))


# =============================================================================
# 他大会の日程
# =============================================================================
def fetch_other_schedule(cache_dir, log=print):
    cache = Path(cache_dir) / "other_schedule.csv"
    rows = []
    try:
        form = E.parse_form_options(E.http_get(E.JDATA_FORM_URL))
        season_vals, _ = E.resolve_search_params(form)
        frames = [(v, lab) for v, lab in form.get("competition_frame_ids", [])
                  if v and re.search(OTHER_RE, lab) and not re.search(E.DROP_COMP, lab)]
        if not frames:
            log("他大会の日程: 検索条件に ACL・天皇杯の項目が見つかりません")
        for s in E.SEASONS[-2:]:
            for fid, lab in frames:
                raw = E.parse_jdata_table(E.http_get(E.JDATA_URL, {"competition_years": season_vals[s],
                                                                   "competition_frame_ids": fid,
                                                                   "tv_relay_station_name": ""}))
                if raw.empty:
                    continue
                raw.columns = [E.norm(c) for c in raw.columns]
                d = pd.to_datetime(raw["試合日"].str.extract(r"(\d{2}/\d{2}/\d{2})")[0], format="%y/%m/%d",
                                   errors="coerce")
                for dd, h, a in zip(d, raw["ホーム"], raw["アウェイ"]):
                    if pd.isna(dd):
                        continue
                    rows.append({"date": dd.strftime("%Y-%m-%d"), "team": E.to_short(h), "comp": lab})
                    rows.append({"date": dd.strftime("%Y-%m-%d"), "team": E.to_short(a), "comp": lab})
        if rows:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).drop_duplicates().to_csv(cache, index=False, encoding="utf-8-sig")
    except Exception as e:  # noqa
        log(f"他大会の日程の取得に失敗（保存済みを使用）: {e}")
    if rows:
        df = pd.DataFrame(rows).drop_duplicates()
    elif cache.exists():
        df = pd.read_csv(cache)
    else:
        df = pd.DataFrame(columns=["date", "team", "comp"])
    SCHED.clear()
    for t, g in df.groupby("team"):
        SCHED[t] = sorted(pd.to_datetime(g["date"]).tolist())
    log(f"他大会の日程: {len(df) // 2}試合・{len(SCHED)}チーム（休養日数に反映）")
    return df


def last_other(team, before):
    ds = SCHED.get(team)
    if not ds:
        return None
    i = bisect_left(ds, pd.Timestamp(before).normalize())
    return ds[i - 1] if i else None


# =============================================================================
# チームごとの『ずれ』
# =============================================================================
def venue_residuals(home, away, y, P):
    S = {"h": {}, "a": {}}; W = {"h": {}, "a": {}}
    val = lambda s, t: S[s].get(t, 0.0) / (W[s].get(t, 0.0) + VENUE_PRIOR)  # noqa
    vh = np.zeros(len(y)); va = np.zeros(len(y))
    for i, (h, a, yy) in enumerate(zip(home, away, y)):
        vh[i], va[i] = val("h", h), val("a", a)
        p = P[i]
        dh = (3 if yy == 0 else 1 if yy == 1 else 0) - (3 * p[0] + p[1])
        da = (3 if yy == 2 else 1 if yy == 1 else 0) - (3 * p[2] + p[1])
        for s_, t, d in (("h", h, dh), ("a", a, da)):
            S[s_][t] = VENUE_DECAY * S[s_].get(t, 0.0) + d
            W[s_][t] = VENUE_DECAY * W[s_].get(t, 0.0) + 1.0
    return vh, va, {s_: {t: val(s_, t) for t in S[s_]} for s_ in ("h", "a")}


def goal_residuals(home, away, hg, ag, lh, la):
    S = {"att": {}, "def": {}}; W = {"att": {}, "def": {}}
    val = lambda s, t: S[s].get(t, 0.0) / (W[s].get(t, 0.0) + GOAL_PRIOR)  # noqa
    n = len(home)
    gh = np.zeros(n); ga = np.zeros(n)
    for i in range(n):
        h, a = home[i], away[i]
        gh[i] = val("att", h) - val("def", h)
        ga[i] = val("att", a) - val("def", a)
        if not (np.isfinite(lh[i]) and np.isfinite(la[i])):
            continue
        for s_, t, d in (("att", h, hg[i] - lh[i]), ("def", h, ag[i] - la[i]),
                         ("att", a, ag[i] - la[i]), ("def", a, hg[i] - lh[i])):
            S[s_][t] = GOAL_DECAY * S[s_].get(t, 0.0) + d
            W[s_][t] = GOAL_DECAY * W[s_].get(t, 0.0) + 1.0
    return gh, ga, {s_: {t: val(s_, t) for t in S[s_]} for s_ in ("att", "def")}


def recent_totals(res):
    r = res.reset_index(drop=True)
    tot = (r["hg"] + r["ag"]).to_numpy(float)
    long = pd.concat([pd.DataFrame({"i": r.index, "s": 0, "team": r["home"], "date": r["date"], "t": tot}),
                      pd.DataFrame({"i": r.index, "s": 1, "team": r["away"], "date": r["date"], "t": tot})])
    long = long.sort_values(["team", "date", "i"]).reset_index(drop=True)
    long["avg"] = long.groupby("team", sort=False)["t"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=2).mean()).fillna(2.6)
    h = long[long["s"] == 0].set_index("i").sort_index()["avg"].to_numpy()
    a = long[long["s"] == 1].set_index("i").sort_index()["avg"].to_numpy()
    return h, a


def build_recent(res, n=10):
    RECENT.clear()
    r = res.sort_values("date")
    for side, other, gf, ga, ha in (("home", "away", "hg", "ag", "H"), ("away", "home", "ag", "hg", "A")):
        for t, d, o, f, a in zip(r[side], r["date"], r[other], r[gf], r[ga]):
            RECENT.setdefault(t, []).append({"d": pd.Timestamp(d).strftime("%m/%d"), "dt": pd.Timestamp(d),
                                             "opp": o, "ha": ha, "gf": int(f), "ga": int(a)})
    for t in RECENT:
        RECENT[t] = sorted(RECENT[t], key=lambda x: x["dt"], reverse=True)[:n]


def recent_of(team, before=None, n=5):
    xs = RECENT.get(team, [])
    if before is not None:
        b = pd.Timestamp(before).normalize()
        xs = [x for x in xs if x["dt"] < b]
    xs = xs[:n]
    return [{k: x[k] for k in ("d", "opp", "ha", "gf", "ga")} for x in xs]


def recent_stats(team, before=None):
    x5, x10 = recent_of(team, before, 5), recent_of(team, before, 10)
    s = lambda xs, k: sum(x[k] for x in xs)  # noqa
    return {"n5": len(x5), "gf5": s(x5, "gf"), "ga5": s(x5, "ga"),
            "n10": len(x10), "gf10": round(s(x10, "gf") / max(len(x10), 1), 2),
            "ga10": round(s(x10, "ga") / max(len(x10), 1), 2),
            "cs5": sum(1 for x in x5 if x["ga"] == 0), "fts5": sum(1 for x in x5 if x["gf"] == 0)}


# =============================================================================
# 投票率の動き（販売期間中の推移）
# =============================================================================
def load_vote_shift(state, card=None, log=print):
    VSHIFT.clear()
    arch = state.get("archive", {})
    n = 0
    for key, tr in (state.get("vote_track") or {}).items():
        if not tr or len(tr) < 2:
            continue
        a, b = np.array(tr[0]["v"], float), np.array(tr[-1]["v"], float)
        if a.shape != b.shape or a.ndim != 2:
            continue
        e = arch.get(key)
        rows = e.get("rows", []) if e else []
        if not rows and card is not None and len(card):
            rnd = int(key.split("|")[0])
            g = card[(card["kind"] == "toto") & (card["round"] == rnd)].sort_values("no")
            rows = [{"date": str(d), "home": h, "away": aw} for d, h, aw in zip(g["date"], g["home"], g["away"])]
        for i, r in enumerate(rows):
            if i >= len(a):
                break
            k = (str(r["date"])[:10], E.to_short(r["home"]), E.to_short(r["away"]))
            VSHIFT[k] = (b[i] - a[i]).tolist()
            n += 1
    log(f"投票率の動き: {n}試合分（検討要素『投票の直前の偏り』に使用）")
    return n


def _vshift(d, h, a):
    d = pd.Timestamp(d).strftime("%Y-%m-%d")
    v = VSHIFT.get((d, h, a))
    return v if v else [0.0, 0.0, 0.0]


# =============================================================================
# engine への適用
# =============================================================================
_orig = {}


def install(log=print):
    if _orig:
        return
    _orig.update(team_form=E.team_form, match_features=E.match_features, feat_values=E.feat_values,
                 train=E.train, features=E.Predictor.features)

    def team_form(res, team, before, n=5):
        f = _orig["team_form"](res, team, before, n)
        lo = last_other(team, before)
        if lo is not None and (f.get("last") is None or lo > f["last"]):
            f = dict(f)
            f["last"] = lo
            f["other"] = True
        return f

    def match_features(res):
        mf = _orig["match_features"](res).copy()
        r = res.reset_index(drop=True)
        if SCHED:
            for side, col in (("home", "rest_h"), ("away", "rest_a")):
                vals = mf[col].to_numpy(float).copy()
                for i, (t, d) in enumerate(zip(r[side], r["date"])):
                    lo = last_other(t, d)
                    if lo is not None:
                        vals[i] = min(vals[i], max((pd.Timestamp(d) - lo).days, 0))
                mf[col] = np.clip(vals, 0, 21)
        mf["midweek"] = [is_midweek(d) for d in r["date"]]
        mf["rtot_h"], mf["rtot_a"] = recent_totals(r)
        return mf

    def feat_values(P, F):
        X = _orig["feat_values"](P, F)
        n = len(P)
        mw = E._fcol(F, "midweek", n)
        X["midweek_draw"] = mw
        X["midweek_home"] = mw
        X["venue_diff"] = np.clip(E._fcol(F, "venue_h", n) - E._fcol(F, "venue_a", n), -2, 2)
        X["goal_form_diff"] = np.clip(E._fcol(F, "gform_h", n) - E._fcol(F, "gform_a", n), -2, 2)
        X["recent_low"] = np.clip(2.6 - (E._fcol(F, "rtot_h", n) + E._fcol(F, "rtot_a", n)) / 2, -2, 2)
        prog = E._fcol(F, "prog", n)
        X["late_draw"] = (prog >= LATE_PROG).astype(float)
        X["home_dog"] = np.clip(P[:, 2] - P[:, 0], 0, 1)
        X["vote_shift"] = np.clip(E._fcol(F, "vs_h", n) - E._fcol(F, "vs_a", n), -0.5, 0.5) * 2
        return X

    def train(res, today=None, hp=None, log=print):
        M = _orig["train"](res, today=today, hp=hp, log=log)
        o = M["oos"]
        n = len(o["y"])
        r = res.sort_values("date").reset_index(drop=True).iloc[-n:].reset_index(drop=True)
        o["F"]["midweek"] = np.array([is_midweek(d) for d in o["dates"]], float)
        vh, va, last = venue_residuals(o["home"], o["away"], o["y"], o["P_base"])
        o["F"]["venue_h"], o["F"]["venue_a"] = vh, va
        lh = np.asarray(o["F"].get("lam_h", np.full(n, np.nan)), float)
        la = np.asarray(o["F"].get("lam_a", np.full(n, np.nan)), float)
        gh, ga, glast = goal_residuals(list(o["home"]), list(o["away"]), r["hg"].to_numpy(float),
                                       r["ag"].to_numpy(float), lh, la)
        o["F"]["gform_h"], o["F"]["gform_a"] = gh, ga
        th, ta = recent_totals(res.sort_values("date").reset_index(drop=True))
        o["F"]["rtot_h"], o["F"]["rtot_a"] = th[-n:], ta[-n:]
        vs = [_vshift(d, h, a) for d, h, a in zip(o["dates"], o["home"], o["away"])]
        o["F"]["vs_h"] = np.array([v[0] for v in vs], float)
        o["F"]["vs_a"] = np.array([v[2] for v in vs], float)
        asof = pd.Timestamp(o["dates"].max())
        VENUE.update(h=last["h"], a=last["a"], asof=asof)
        GOALF.update(att=glast["att"], **{"def": glast["def"]}, asof=asof)
        build_recent(res)
        return M

    def features(self, h, a, md, *args, **kw):
        F = _orig["features"](self, h, a, md, *args, **kw)
        F["midweek"] = is_midweek(md)
        cur = VENUE["asof"] is not None and pd.Timestamp(md) >= VENUE["asof"] - pd.Timedelta(days=3)
        F["venue_h"] = VENUE["h"].get(h, 0.0) if cur else 0.0
        F["venue_a"] = VENUE["a"].get(a, 0.0) if cur else 0.0
        g = lambda t: GOALF["att"].get(t, 0.0) - GOALF["def"].get(t, 0.0)  # noqa
        F["gform_h"] = g(h) if cur else 0.0
        F["gform_a"] = g(a) if cur else 0.0
        F["rtot_h"] = rt(h, md)
        F["rtot_a"] = rt(a, md)
        v = _vshift(md, h, a)
        F["vs_h"], F["vs_a"] = float(v[0]), float(v[2])
        return F

    def rt(team, md):
        xs = recent_of(team, md, 5)
        return float(np.mean([x["gf"] + x["ga"] for x in xs])) if len(xs) >= 2 else 2.6

    E.team_form, E.match_features, E.feat_values, E.train = team_form, match_features, feat_values, train
    E.Predictor.features = features
    E.FEAT_INFO["midweek_draw"] = ("平日開催の引き分け補正", "平日（祝日以外）の試合の引き分けの出やすさを補正")
    E.FEAT_INFO["midweek_home"] = ("平日開催のホーム補正", "平日（祝日以外）の試合のホーム有利の強さを補正")
    E.FEAT_INFO["venue_diff"] = ("ホーム・アウェイ別の得意不得意",
                                 "ホームで予想以上に勝点を取るチーム・アウェイで取りこぼすチームを反映")
    E.FEAT_INFO["goal_form_diff"] = ("得点・失点の調子",
                                     "最近の得点が期待得点を上回る（失点が期待を下回る）チームを有利に見る")
    E.FEAT_INFO["recent_low"] = ("直近の得点環境", "両チームの直近5試合が少ない得点で推移していると引き分けを多めに見る")
    E.FEAT_INFO["late_draw"] = ("終盤の引き分け", "シーズン最終盤（進み具合85%以上）の試合の引き分けの出やすさを補正")
    E.FEAT_INFO["home_dog"] = ("格下ホームの粘り", "アウェイが本命の試合ほど、ホーム側（勝ち・引き分け）に確率を戻す")
    E.FEAT_INFO["vote_shift"] = ("投票の直前の偏り",
                                 "販売期間中に投票が大きく動いた方向が当たるか外れるかを学習して反映")
    for f in ("midweek_draw", "recent_low", "late_draw"):
        if f not in E.DRAW_FEATS:
            E.DRAW_FEATS.append(f)
    for f in ("midweek_home", "venue_diff", "goal_form_diff", "home_dog", "vote_shift"):
        if f not in E.SIDE_FEATS:
            E.SIDE_FEATS.append(f)
    for f in NEW_FEATS:
        if f not in E.STACK_FEATS:
            E.STACK_FEATS.append(f)
    for k, v in (("midweek", 0.0), ("venue_h", 0.0), ("venue_a", 0.0), ("gform_h", 0.0), ("gform_a", 0.0),
                 ("rtot_h", 2.6), ("rtot_a", 2.6), ("vs_h", 0.0), ("vs_a", 0.0)):
        if k not in E.F_KEYS:
            E.F_KEYS.append(k)
        E.F_DEFAULT[k] = v
    E.COMMODITY.update(MINI_COMMODITY)

    # v8: 学習のあとに『改悪を防ぐ仕組み』（guard.py）で使う補正を決め直す
    import guard as GD
    import learning as LRN
    _orig["update"] = LRN.update

    def update(state, M, new_reviews, log=print, res=None):
        L = _orig["update"](state, M, new_reviews, log=log, res=res)
        try:
            P, F, y, w, _src = LRN.training_set(M, state)
            GD.apply(state, L, M, P, F, y, w, log)
        except Exception as e:  # noqa
            log(f"補正の選び直しで失敗（これまでの補正のまま続行）: {e}")
        return L

    LRN.update = update


def prepare_learning(state, log=print):
    """updater.py から load_state の直後に呼ばれる。投票率の動きもここで読み込む"""
    try:
        load_vote_shift(state, log=log)
    except Exception as e:  # noqa
        log(f"投票率の動きの読み込みに失敗（続行）: {e}")
    L = state.get("learning")
    if not L:
        return
    pool = L.setdefault("pool", [])
    added = [f for f in NEW_FEATS if f not in pool]
    pool += added
    if added:
        names = "・".join(f"「{E.FEAT_INFO[f][0]}」" for f in added)
        L.setdefault("history", []).append({
            "at": E.now_jst().strftime("%Y/%m/%d %H:%M"), "round": None, "event": "候補追加",
            "detail": f"{names} を検討要素に追加（過去全試合で検証して効果があれば採用）"})
        L["scores"] = {}
        log(f"検討要素を追加: {names}")


def fetch_mini_votes(rnd, kind, n, log=print):
    try:
        html = E.http_get(E.VOTE_URL, {"holdCntId": rnd, "commodityId": MINI_COMMODITY[kind]})
        text = E.html_text(html)
        if kind.replace(" ", "") not in text.replace(" ", ""):
            log(f"{kind} 投票率: 専用ページを確認できず（totoの投票率で代用）")
            return None
        return E.parse_vote_rates(html, n, 3)
    except Exception as e:  # noqa
        log(f"{kind} 投票率の取得に失敗（totoの投票率で代用）: {e}")
        return None
