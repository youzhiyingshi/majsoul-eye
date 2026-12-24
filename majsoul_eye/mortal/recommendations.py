"""四麻 Mortal 合法动作的相对权重。仅依赖标准库，也用于隔离的推理进程。"""

import math


TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + [
    "5mr", "5pr", "5sr"]
CALL_BITS = sum(1 << i for i in range(38, 43))


def rank_actions(meta):
    """先对全部合法 Q 值归一化，再截取前三。温度沿用随附 Akagi 的 0.3。"""
    mask = int(meta.get("mask_bits") or 0)
    indices = [i for i in range(46) if mask & (1 << i)]
    values = meta.get("q_values") or []
    if not indices or len(indices) != len(values) or not all(map(math.isfinite, values)):
        return []
    peak = max(values)
    scores = [math.exp((v - peak) / 0.3) for v in values]
    total = sum(scores)
    return sorted(zip(indices, (x / total for x in scores)),
                  key=lambda pair: -pair[1])[:3]


def candidate(index, event, state, reach_tile):
    if index < 37:
        return dict(type="dahai", pai=TILES[index])
    if index == 37:
        return dict(type="reach", pai=reach_tile)
    if index >= 43:
        return dict(type=("hora", "ryukyoku", "none")[index - 43])
    pai = event.get("pai")
    if index == 42:
        if event["type"] == "dahai":
            return dict(type="daiminkan", pai=pai)
        for kind in ("ankan", "kakan"):
            options = getattr(state, kind + "_candidates")()
            if options:
                return dict(type=kind, pai=options[0])
        return dict(type="kan")
    plain = pai.removesuffix("r")
    if index == 41:
        used = [plain, plain]
    else:
        offsets = ((1, 2), (-1, 1), (-2, -1))[index - 38]
        used = [f"{int(plain[0]) + offset}{plain[1]}" for offset in offsets]
    for j, tile in enumerate(used):
        if tile in ("5m", "5p", "5s") and state.akas_in_hand["mps".index(tile[1])]:
            used[j] += "r"
            break
    return dict(type="pon" if index == 41 else "chi", pai=pai, consumed=used)


def can_call(state):
    cans = getattr(state, "last_cans", None)
    return any(getattr(cans, key, False) for key in (
        "can_chi_low", "can_chi_mid", "can_chi_high", "can_pon", "can_daiminkan"))


def annotate(action, event, state, peek_reach):
    meta = action.get("meta") or {}
    ranked = rank_actions(meta)
    reach_tile = None
    if action["type"] == "reach" or any(i == 37 for i, _ in ranked):
        reach_tile = peek_reach()
        if reach_tile and action["type"] == "reach":
            action["pai"] = reach_tile
    if action["type"] == "none" and event["type"] == "dahai" and (
            int(meta.get("mask_bits") or 0) & CALL_BITS or can_call(state)):
        action.update(can_call=True, pai=event["pai"])
    rows = []
    for index, weight in ranked:
        row = candidate(index, event, state, reach_tile)
        if row["type"] == "none" and event["type"] == "dahai":
            row["pai"] = event["pai"]
        if not rows and row["type"] == action["type"]:
            for field in ("pai", "consumed", "tsumogiri"):
                if field in action:
                    row[field] = action[field]
        rows.append(dict(row, weight=weight))
    if rows:
        action["recommendations"] = rows
