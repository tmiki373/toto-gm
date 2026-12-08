# -*- coding: utf-8 -*-
"""
予想の補正の選び方   v8（改悪を防ぐ仕組み）

  1) 候補を3つに絞って比べる
       ・補正なし           : 基本モデル（ポアソン＋Elo）の確率そのまま
       ・現在の補正         : これまでの方法で選ばれた補正
       ・縮小推定（全要素） : すべての検討要素を入れ、効かない要素の係数を0に寄せる
  2) 時間順の答え合わせ（古い期間で学習 → 新しい期間で採点）を4回
  3) いま使っているモデルより、次をすべて満たすときだけ入れ替える
       ・対数損失が 0.0005 以上良い ・良くなる確率95%以上 ・4回中3回以上で良い ・RPSが悪化しない
     いま使っているモデルが『補正なし』より確かに悪い場合は、補正なしに戻す
"""
import numpy as np

import engine as E

REGS = [0.01, 0.03, 0.1, 0.3, 1.0]
MARGIN = 0.0005
MIN_FOLDS = 3
CONF = 0.95
NAMES = {"none": "補正なし", "greedy": "現在の補正", "ridge": "縮小推定（全要素）"}


def _ll(Q, y):
    return -np.log(np.clip(Q[np.arange(len(y)), y], 1e-9, 1))


def _rps(Q, y):
    oh = np.eye(3)[y]
    cp, co = np.cumsum(Q, 1)[:, :2], np.cumsum(oh, 1)[:, :2]
    return np.sum((cp - co) ** 2, axis=1) / 2


def _fit(active, reg, P, F, y, w):
    return E.Stacker(active).fit(P, F, y, w, reg=reg)


def _pick_reg(active, P, F, y, w):
    n = len(y)
    cut = int(n * 0.75)
    if cut < 50 or n - cut < 30:
        return 0.1
    best, best_ll = REGS[0], np.inf
    for reg in REGS:
        st = _fit(active, reg, P[:cut], E.subF(F, np.arange(cut)), y[:cut], w[:cut])
        idx = np.arange(cut, n)
        Q = st.apply(P[idx], E.subF(F, idx))
        ll = float(np.sum(w[idx] * _ll(Q, y[idx])) / w[idx].sum())
        if ll < best_ll:
            best, best_ll = reg, ll
    return best


def candidates(L):
    greedy = [a for a in L.get("active", []) if a in E.STACK_FEATS]
    return {"none": ([], None), "greedy": (greedy, 0.01), "ridge": (list(E.STACK_FEATS), "auto")}


def walk_forward(P, F, y, w, cands, k=5):
    ch = np.array_split(np.arange(len(y)), k)
    te = np.concatenate(ch[1:])
    out = {}
    for name, (active, reg) in cands.items():
        Qs, regs = [], []
        for j in range(1, k):
            tr, t = np.concatenate(ch[:j]), ch[j]
            if not active:
                Qs.append(P[t]); continue
            r = _pick_reg(active, P[tr], E.subF(F, tr), y[tr], w[tr]) if reg == "auto" else reg
            regs.append(r)
            st = _fit(active, r, P[tr], E.subF(F, tr), y[tr], w[tr])
            Qs.append(st.apply(P[t], E.subF(F, t)))
        Q = np.vstack(Qs)
        out[name] = {"Q": Q, "ll": _ll(Q, y[te]), "rps": _rps(Q, y[te]), "regs": regs}
    folds = [np.arange(sum(len(c) for c in ch[1:j]), sum(len(c) for c in ch[1:j + 1])) for j in range(1, k)]
    return out, te, folds


def compare(a, b, w, folds, n_boot=2000, seed=0):
    """a に対する b の改善（プラスが b の勝ち）"""
    d = a["ll"] - b["ll"]
    mean = float(np.sum(w * d) / w.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    ww = w[idx]
    bs = (d[idx] * ww).sum(1) / ww.sum(1)
    p_better = float(np.mean(bs > 0))
    wins = sum(1 for f in folds if len(f) and np.sum(w[f] * d[f]) > 0)
    drps = float(np.sum(w * (a["rps"] - b["rps"])) / w.sum())
    return {"dll": mean, "p": p_better, "wins": wins, "drps": drps,
            "lo": float(np.percentile(bs, 5)), "hi": float(np.percentile(bs, 95))}


def decide(res, wt, folds, champion):
    champ = champion if champion in res else "greedy"
    best = min(res, key=lambda k: float(np.sum(wt * res[k]["ll"]) / wt.sum()))
    notes = []
    choice = champ
    if best != champ:
        c = compare(res[champ], res[best], wt, folds)
        ok = c["dll"] >= MARGIN and c["p"] >= CONF and c["wins"] >= MIN_FOLDS and c["drps"] >= 0
        notes.append(f"「{NAMES[best]}」は「{NAMES[champ]}」より 対数損失 {c['dll']:+.4f}・"
                     f"良くなる確率 {c['p']:.0%}・{c['wins']}/{len(folds)}区間で良い・RPS {c['drps']:+.4f}"
                     f" → {'入れ替え' if ok else '入れ替え条件を満たさず据え置き'}")
        if ok:
            choice = best
    if choice != "none":
        c = compare(res["none"], res[choice], wt, folds)
        if c["dll"] < 0 and c["p"] <= 1 - CONF:
            notes.append(f"「{NAMES[choice]}」は補正なしより確かに悪い（{c['dll']:+.4f}）→ 補正なしに戻す")
            choice = "none"
    return choice, notes


def apply(state, L, M, P, F, y, w, log=print):
    """learning.update の後に呼ぶ。L['stacker'] と M['stacker'] を選ばれたモデルに置き換える"""
    g = L.setdefault("guard", {})
    cands = candidates(L)
    res, te, folds = walk_forward(P, F, y, w, cands)
    wt = w[te]
    table = {}
    for k, r in res.items():
        table[k] = {"name": NAMES[k], "ll": float(np.sum(wt * r["ll"]) / wt.sum()),
                    "rps": float(np.sum(wt * r["rps"]) / wt.sum()),
                    "acc": float(np.sum(wt * (r["Q"].argmax(1) == y[te])) / wt.sum())}
        log(f"比較 {NAMES[k]}: 対数損失 {table[k]['ll']:.4f}・RPS {table[k]['rps']:.4f}・本命的中 {table[k]['acc']:.1%}")
    champion = g.get("choice", "greedy")
    choice, notes = decide(res, wt, folds, champion)
    for n in notes:
        log("  " + n)
    active, reg = cands[choice]
    if reg == "auto":
        reg = _pick_reg(active, P, F, y, w)
    st = _fit(active, reg, P, F, y, w) if active else E.Stacker([])
    if not active:
        st.theta = np.array([])
    L["stacker"] = st.to_dict()
    L["active"] = list(active) + [a for a in L.get("active", []) if a in ("vote", "market")]
    M["stacker"] = st
    M.setdefault("backtest", []).append({"name": f"採用：{NAMES[choice]}",
                                         **E.metrics(res[choice]["Q"], y[te], wt)})
    if choice != champion:
        L.setdefault("history", []).append({
            "at": E.now_jst().strftime("%Y/%m/%d %H:%M"), "round": None, "event": "調整",
            "detail": f"使う補正を「{NAMES.get(champion, champion)}」→「{NAMES[choice]}」に変更（{notes[-1] if notes else ''}）"})
    g.update({"choice": choice, "reg": reg, "table": table, "notes": notes, "n": int(len(te))})
    log(f"使う補正: {NAMES[choice]}" + (f"（寄せる強さ {reg}）" if active else ""))
    return choice
