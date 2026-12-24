"""自家吃/碰/明杠的第一版流式识别。

输入来自两个视觉事实：
  · OwnHandTracker.call_candidates：没有摸牌位时自家暗手一次少 >=2 张，
    并给出了少掉的牌名；
  · RiverTracker.removals：某个牌河槽位被清空及其旧牌名。

如果最近一条非自家牌河移除记录与这次暗手收缩对应：
  · 少 2 张 + 被鸣牌 = 碰或吃（吃必须来自左家 / actor 3）；
  · 少 3 张 + 被鸣牌 = 明杠。

暗杠、加杠、以及对家副露的具体组成需要额外的手牌区/副露区识别；当前
返回 None 时由上层用 meld 阻塞问题暂停 Session。
"""

from __future__ import annotations

from collections import Counter

from ..protocol.events import SEAT_TO_ACTOR, Event
from ..vision.meld_reader import MeldSnapshot
from .own_events import CallCandidate
from .river_tracker import RiverRemoval


def _base(tile: str) -> str:
    return tile[:2] if len(tile) == 3 and tile.endswith("r") else tile


def _is_sequence(tiles: tuple[str, ...]) -> bool:
    t = [_base(x) for x in tiles]
    if len(t) != 3 or any(len(x) != 2 for x in t):
        return False
    suit = t[0][1]
    if suit not in "mps" or any(x[1] != suit for x in t):
        return False
    try:
        ranks = sorted(int(x[0]) for x in t)
    except ValueError:
        return False
    return len(set(ranks)) == 3 and ranks == [ranks[0], ranks[0] + 1, ranks[0] + 2]


def _removal_candidates(removals: list[RiverRemoval], used: set[int], *,
                        t: float, max_age: float) -> list[tuple[int, RiverRemoval]]:
    """按时间从近到远给出可用的牌河移除记录。

    之前只检查最近的一条：若最近一次移除其实是别家牌河的识别抖动，真正的
    被鸣牌（稍早一条）就永远配不上，Session 随后被 meld 阻塞。
    """
    cands = [
        (idx, rem) for idx, rem in enumerate(removals)
        if idx not in used and rem.seat != "self"
        and t - max_age <= rem.t <= t + 0.5
    ]
    cands.sort(key=lambda item: abs(float(item[1].t) - float(t)))
    return cands


def resolve_self_call(call: CallCandidate, removals: list[RiverRemoval],
                      used: set[int], *, max_age: float = 3.0) -> Event | None:
    """把暗手收缩与一条牌河移除配对，返回 chi/pon/daiminkan 事件。"""
    lost = call.lost
    candidates = _removal_candidates(removals, used, t=call.t, max_age=max_age)
    # 立直动画后牌河可能晚一帧才消失。只放行三张明牌与暗手差额完全一致的唯一移除。
    if len(lost) == 2 and len(call.meld_added) == 3:
        late = [(i, r) for i, r in enumerate(removals)
                if i not in used and r.seat != "self" and .5 < r.t-call.t <= 1.
                and Counter((*lost, r.pai)) == Counter(call.meld_added)]
        if len(late) == 1:
            candidates.extend(late)
    for idx, rem in candidates:
        pai = rem.pai
        called = _base(pai)
        if len(lost) == 2:
            if all(_base(x) == called for x in lost):
                kind = "pon"
            elif SEAT_TO_ACTOR[rem.seat] == 3 and _is_sequence(lost + (pai,)):
                kind = "chi"
            else:
                continue
        elif len(lost) == 3 and all(_base(x) == called for x in lost):
            kind = "daiminkan"
        else:
            continue
        used.add(idx)
        return Event(
            kind=kind, actor=0, t=rem.t, frame=call.frame, pai=pai,
            target=SEAT_TO_ACTOR[rem.seat], consumed=tuple(lost), conf=0.9,
            source="call_stream",
            evidence=(f"暗手少 {len(lost)} 张（{','.join(lost)}）+ "
                      f"{rem.seat} 牌河 {pai} 被鸣 → {kind}"),
        )
    return None


def _take_bases(labels: tuple[str, ...], bases: list[str]):
    """按基础牌名依次从牌名序列中取牌，返回 (取出的牌, 剩余牌)。"""
    rest = list(labels)
    taken: list[str] = []
    for want in bases:
        for i, tile in enumerate(rest):
            if _base(tile) == want:
                taken.append(tile)
                rest.pop(i)
                break
        else:
            return None
    return taken, rest


def _chi_pairs(called_base: str, lost_bases: list[str]) -> list[tuple[int, int]]:
    """lost 中所有「两张 + called_base 组成顺子」的下标对。"""
    if len(called_base) != 2 or called_base[1] not in "mps":
        return []
    suit = called_base[1]
    try:
        called_rank = int(called_base[0])
    except ValueError:
        return []
    out: list[tuple[int, int]] = []
    for i in range(len(lost_bases)):
        for j in range(i + 1, len(lost_bases)):
            a, b = lost_bases[i], lost_bases[j]
            if a == b or len(a) != 2 or len(b) != 2:
                continue
            if a[1] != suit or b[1] != suit:
                continue
            try:
                ranks = sorted((called_rank, int(a[0]), int(b[0])))
            except ValueError:
                continue
            if ranks == [ranks[0], ranks[0] + 1, ranks[0] + 2]:
                out.append((i, j))
    return out


def _meld_label_score(meld_bases: list[str], want_bases: list[str]) -> int:
    """副露区读到的牌名（可能有 1 张错读/未知）与候选组成相同的张数。"""
    rest = list(meld_bases)
    score = 0
    for want in want_bases:
        if want in rest:
            rest.remove(want)
            score += 1
    return score


def _resolve_merged_self_call(call: CallCandidate, rem: RiverRemoval,
                              lost: tuple[str, ...],
                              meld_bases: list[str]) -> list[Event] | None:
    """用牌河移除 + 暗手少掉的牌推断「吃/碰/明杠 + 随后打牌」。

    副露区读数可能在鸣牌动画里错一张（实测横放的 4m 被读成 C、赤 5s 被读
    成 5mr），因此不要求副露区牌名全部一致：优先用暗手少掉的牌 + 被鸣牌
    做无歧义推断，副露区读数只用于在多个合法解释之间投票。
    """
    called = rem.pai
    called_base = _base(called)
    target = SEAT_TO_ACTOR[rem.seat]
    lost_bases = [_base(x) for x in lost]
    meld_size = len(meld_bases)
    options: list[tuple[str, tuple[int, ...], int | None, int]] = []

    # 明杠：副露区新增 4 张 + 暗手少 3 张同牌名。明杠后没有立刻打牌。
    if meld_size == 4 and len(lost) == 3 \
            and lost_bases.count(called_base) == 3:
        options.append(("daiminkan", (0, 1, 2), None,
                        _meld_label_score(meld_bases, [called_base] * 4)))

    if meld_size == 3:
        # 碰：暗手少掉的 3 张里至少 2 张与被鸣牌同牌名，剩下一张是打牌。
        if len(lost) == 3 and lost_bases.count(called_base) >= 2:
            same = [i for i, b in enumerate(lost_bases) if b == called_base]
            consumed_idx = tuple(same[:2])
            leftover_idx = next(i for i in range(3) if i not in consumed_idx)
            options.append(("pon", consumed_idx, leftover_idx,
                            _meld_label_score(meld_bases, [called_base] * 3)))
        # 吃：必须来自上家，且暗手少掉的 3 张里有两张与被鸣牌组成顺子。
        if len(lost) == 3 and target == 3:
            for i, j in _chi_pairs(called_base, lost_bases):
                leftover_idx = next(k for k in range(3) if k not in (i, j))
                want = [called_base, lost_bases[i], lost_bases[j]]
                options.append(("chi", (i, j), leftover_idx,
                                _meld_label_score(meld_bases, want)))

    if not options:
        return None
    if len(options) > 1:
        # 多个合法解释（例如手切后暗手同时少 2s/3s/5s，被鸣 4s 时既可能是
        # 吃 2s3s 也可能是吃 3s5s）：必须靠副露区牌名区分，无法区分就放弃。
        best = max(opt[3] for opt in options)
        top = [opt for opt in options if opt[3] == best]
        # 两张相同的牌交换下标仍是同一吃法，赤五与普通五则不能合并。
        outcomes = {(kind, tuple(sorted(lost[i] for i in pair)),
                     lost[rest] if rest is not None else None)
                    for kind, pair, rest, _ in top}
        if best <= 0 or len(outcomes) != 1:
            return None
        options = top

    kind, consumed_idx, leftover_idx, _score = options[0]
    consumed = tuple(lost[i] for i in consumed_idx)
    leftover = lost[leftover_idx] if leftover_idx is not None else None
    events = [Event(
        kind=kind, actor=0, t=float(call.t), frame=call.frame,
        pai=rem.pai, target=target, consumed=consumed, conf=0.85,
        source="call_stream",
        evidence=(f"暗手少 {len(lost)} 张（{lost}），副露区新增 "
                  f"{tuple(meld_bases)}，{rem.seat} 河 {rem.pai} 被鸣 → {kind}"
                  + (f"；其余 {leftover} 为副露后打牌" if leftover else "")),
    )]
    if leftover is not None:
        events.append(Event(
            kind="dahai", actor=0, t=float(call.t) + 0.01,
            frame=call.frame, pai=leftover, tsumogiri=False,
            conf=0.8, source="call_stream",
            evidence=f"{kind} 后立刻打出 {leftover} → 手切",
        ))
    return events


def resolve_self_call_events(call: CallCandidate,
                             removals: list[RiverRemoval],
                             used: set[int], *, max_age: float = 3.0
                             ) -> list[Event]:
    """解析自家副露；合并了副露后打牌的候选会额外返回打牌事件。"""
    simple = resolve_self_call(call, removals, used, max_age=max_age)
    if simple is not None:
        events = [simple]
    else:
        meld = tuple(x for x in call.meld_added if x not in ("?", ""))
        lost = tuple(call.lost)
        if len(lost) < 3 or not (3 <= len(call.meld_added) <= 4):
            return []
        meld_bases = [_base(x) for x in meld]
        events = []
        for idx, rem in _removal_candidates(removals, used, t=call.t,
                                            max_age=5.0):
            events = _resolve_merged_self_call(call, rem, lost, meld_bases)
            if events is None:
                events = []
                continue
            used.add(idx)
            break
        if not events:
            return []
    if events[0].kind == "daiminkan":
        # 大明杠要从岭上摸一张牌。实时链路里常把“鸣牌 + 岭上摸牌”看成一个
        # 合并状态；这里用 before - consumed 与 after 的差补出那张岭上牌。
        # 不补的话 Mortal 只收到大明杠，下一打会被判成从空手牌里打出。
        expected = Counter(call.before) - Counter(call.lost)
        extra = Counter(call.after) - expected
        if sum(extra.values()) == 1:
            pai = next(iter(extra))
            events.append(Event(
                kind="tsumo", actor=0,
                t=max(float(ev.t) for ev in events) + 0.01,
                frame=call.frame, pai=pai, conf=0.8,
                source="call_stream",
                evidence=f"大明杠后岭上摸牌（暗手多出 {pai}）",
            ))
    return events


def _take_one_base(labels: tuple[str, ...], target_base: str):
    """从牌名多重集合里移除一张基础牌名匹配的牌，返回 (移除的牌, 剩余)。"""
    for i, tile in enumerate(labels):
        if _base(tile) == target_base:
            return tile, labels[:i] + labels[i + 1:]
    return None, labels


def _unique_seq_completion(a: str, b: str) -> str | None:
    """顺子里已知两张，返回唯一能补齐第三张的牌名。

    相邻两张（如 2m+3m）两端都能补（1m/4m），有两个解时返回 None，
    与其他歧义情形一样保持阻塞，不猜。
    """
    a, b = _base(a), _base(b)
    if len(a) != 2 or len(b) != 2 or a == b:
        return None
    suit = a[1]
    if suit not in "mps" or b[1] != suit:
        return None
    try:
        ra, rb = int(a[0]), int(b[0])
    except ValueError:
        return None
    if not (1 <= ra <= 9 and 1 <= rb <= 9):
        return None
    out = set()
    for rc in range(1, 10):
        ranks = sorted((ra, rb, rc))
        if len(set(ranks)) == 3 and ranks[1] == ranks[0] + 1 \
                and ranks[2] == ranks[1] + 1:
            out.add(f"{rc}{suit}")
    return next(iter(out)) if len(out) == 1 else None


def _pair_fits_sequence(a: str, b: str) -> bool:
    """两张牌能否同属一个有顺子的花色组（相邻或隔一张）。"""
    a, b = _base(a), _base(b)
    if len(a) != 2 or len(b) != 2 or a == b or a[1] != b[1]:
        return False
    if a[1] not in "mps":
        return False
    try:
        ra, rb = int(a[0]), int(b[0])
    except ValueError:
        return False
    return 1 <= abs(ra - rb) <= 2 and 1 <= min(ra, rb) and max(ra, rb) <= 9


def _resolve_three_tile_call(labels: tuple[str, ...], called_base: str,
                             allow_chi: bool):
    """从新出现的三张明牌推断吃/碰，允许一张未知或被叫牌读错。

    返回 (kind, pai, consumed, tolerance, note)；tolerance=0 表示牌面完全
    自洽，1 表示用了一条容错（缺一张 / 横置被叫牌读错）。只有在唯一解释
    时才返回，多个解释保持 None，交给上层阻塞。

    被叫牌（横置）在真实画面里仍可能读错：牌河给出被鸣牌的真实牌名，而
    副露区另外两张通常读对。所以既容忍“缺一张”，也容忍“known 三张里
    有一张是被叫牌的误读”，但要求剩下的牌 + 被鸣牌能唯一地拼出碰/吃。
    """
    raw = tuple(labels)
    bases = tuple(_base(x) for x in raw)
    n = len(bases)
    if n == 2:
        k1, k2 = bases
        if k1 == called_base and k2 == called_base:
            return ("pon", called_base, raw, 1,
                    "副露区第三张未知，按碰推断")
        if allow_chi:
            if k1 != called_base and k2 != called_base:
                if _is_sequence((called_base, k1, k2)):
                    return ("chi", called_base, raw, 1,
                            "副露区一张未知，按已知两张与被鸣牌成顺子推断")
            elif (k1 == called_base) != (k2 == called_base):
                other = k2 if k1 == called_base else k1
                other_raw = raw[1] if k1 == called_base else raw[0]
                completion = _unique_seq_completion(called_base, other)
                if completion is not None:
                    order = sorted((other_raw, completion))
                    return ("chi", called_base, tuple(order), 1,
                            f"副露区一张未知，按 {called_base}/{other} 唯一补全")
        return None
    if n != 3:
        return None

    if all(x == called_base for x in bases):
        taken, rest = _take_one_base(raw, called_base)
        return ("pon", called_base, rest, 0, "")
    if allow_chi and called_base in bases and _is_sequence(bases):
        _called, rest = _take_one_base(raw, called_base)
        return ("chi", called_base, rest, 0, "")

    options = {}
    # 已知多出一张和被叫牌不一致：被叫牌本身读对时，另外两张同牌 + 一张
    # 误读 → 只能是碰（选两张被叫牌名的牌作为手里的牌）。
    if bases.count(called_base) >= 2:
        others = [b for b in bases if b != called_base]
        # 若多出来的那张和被叫牌还能组成顺子（例如 1m/3m 被读错成
        # 1m/1m/3m），碰和吃都说得通，不能硬判碰。只有在吃不可能时才取碰。
        ambiguous = allow_chi and any(
            _pair_fits_sequence(called_base, b) for b in others)
        if not ambiguous:
            same = [x for x in raw if _base(x) == called_base]
            options[("pon", called_base)] = (
                "pon", called_base, tuple(same[:2]), 1,
                "副露区多出一张不一致读数，按两张被叫牌推断碰")
    if not allow_chi:
        # 吃不允许（不是上家弃牌）时才能这样反推：牌河/横置牌读作 Y，
        # 副露区却有两张同牌 X。横置的被叫牌容易读错，且牌河对被鸣走
        # 那张的读数可能同样错（实测 2p 在两处都被读成 4p）。
        counts = Counter(bases)
        for base, cnt in counts.items():
            if cnt == 2 and bases.count(called_base) == 1:
                same = [x for x in raw if _base(x) == base]
                options[("pon", base)] = (
                    "pon", base, tuple(same[:2]), 1,
                    f"牌河/横置牌读作 {called_base}，副露区两张 {base} → 按碰 {base} 推断")
    if allow_chi:
        # 被叫牌横置被读成别的牌名：另外两张正确读数 + 被鸣牌成唯一顺子。
        for i, j in ((0, 1), (0, 2), (1, 2)):
            x, y = bases[i], bases[j]
            if _is_sequence((called_base, x, y)):
                options[("chi", called_base, tuple(sorted((x, y))))] = (
                    "chi", called_base, tuple(sorted((raw[i], raw[j]))), 1,
                    f"副露区被叫牌读数不一致，按 {called_base}+{x}+{y} 推断吃")
    if len(options) != 1:
        return None
    return next(iter(options.values()))


def resolve_opponent_call(actor_seat: str, prev: MeldSnapshot,
                          curr: MeldSnapshot, removal: RiverRemoval | None,
                          *, frame: int = -1) -> Event | None:
    """用副露区前后快照 + 最近牌河移除解析对家的吃/碰/明杠。

    ``prev`` 是上一次确认的该家副露快照，``curr`` 是鸣牌后读取的快照。
    只有新增牌组能无歧义地对应到被鸣牌时才返回事件；否则返回 None，由
    上层继续阻塞，不猜测。允许一张牌未知或被叫牌横置读错，但只在唯一
    解释时接受。
    """
    if removal is None or actor_seat == "self" or removal.seat == actor_seat:
        return None
    added, total_delta = curr.added_since(prev)
    actor = SEAT_TO_ACTOR[actor_seat]
    target = SEAT_TO_ACTOR[removal.seat]
    called = removal.pai
    called_base = _base(called)
    labels = tuple(sorted(added.elements()))
    added_n = len(labels)
    allow_chi = target == (actor - 1) % 4

    inferred = None
    if total_delta == 3:
        inferred = _resolve_three_tile_call(labels, called_base, allow_chi)
    elif (total_delta == 2 and added_n == 3 and prev.total > 0):
        # 前一副露若是暗杠/杠，牌背未切出会让总块数基准偏小；但新一组
        # 三张已经很清楚，按已知牌面仍能无歧义地区分吃/碰。
        inferred = _resolve_three_tile_call(labels, called_base, allow_chi)
    elif total_delta == 4:
        # 明杠的 4 张牌全部来自亮出的牌组；允许 1 张是未知（低置信度/牌背）。
        if added_n < 3 or total_delta - added_n > 1:
            return None
        bases = tuple(_base(x) for x in labels)
        if added_n == 4:
            if all(x == called_base for x in bases):
                _called, rest = _take_one_base(labels, called_base)
                inferred = ("daiminkan", called, tuple(rest), 0, "")
            elif bases.count(called_base) == 3:
                same = [x for x in labels if _base(x) == called_base]
                inferred = ("daiminkan", called, tuple(same), 1,
                            "副露区多出一张不一致读数，按三张被叫牌推断明杠")
            else:
                counts = Counter(bases)
                for base, cnt in counts.items():
                    if base != called_base and cnt == 3 \
                            and bases.count(called_base) == 1:
                        same = [x for x in labels if _base(x) == base]
                        inferred = (
                            "daiminkan", base, tuple(same[:3]), 1,
                            f"牌河/横置牌读作 {called_base}，副露区三张 {base} "
                            f"→ 按明杠 {base} 推断")
                        break
        elif all(x == called_base for x in bases):
            # 3 张已知同牌名 + 1 张未知；第 4 张被鸣牌补入，消耗的 3 张
            # 都应是同牌名（这是有明确边界的结构推断）。
            inferred = ("daiminkan", called, labels, 0, "")
    if inferred is None:
        return None

    kind, pai, consumed, tolerance, note = inferred
    evidence = (f"{actor_seat} 副露区新增 {total_delta} 块/已知 "
                f"{dict(added)}；{removal.seat} 牌河 {called} 被鸣 → {kind}")
    if note:
        evidence += f"（{note}）"
    if pai != called:
        evidence += f"；被叫牌实际按 {pai} 处理"
    return Event(
        kind=kind, actor=actor, t=removal.t, frame=frame, pai=pai,
        target=target, consumed=tuple(consumed),
        conf=0.85 if tolerance == 0 else 0.72,
        source="meld_reader", evidence=evidence,
    )


def resolve_opponent_self_kan(actor_seat: str, prev: MeldSnapshot,
                              curr: MeldSnapshot, *, t: float,
                              frame: int = -1) -> Event | None:
    """副露区新增 4 块且含牌背 → 别家暗杠。

    暗杠没有牌河移除记录，也没有可用的 call target；牌名从新组的已知明牌
    推断，要求至少一张已知且基础牌名一致，其余按牌背补齐。
    """
    if actor_seat == "self":
        return None
    added, delta = curr.added_since(prev)
    if delta != 4:
        return None
    if curr.back_count - prev.back_count < 2:
        return None
    known = [lab for lab in added.elements() if lab != "?"]
    if not known:
        return None
    if len({_base(x) for x in known}) != 1:
        return None
    pai = max(set(known), key=known.count)
    return Event(
        kind="ankan", actor=SEAT_TO_ACTOR[actor_seat], t=t, frame=frame,
        pai=pai, consumed=(pai,) * 4, conf=0.85, source="meld_reader",
        evidence=(f"{actor_seat} 副露区新增 4 块且含 "
                  f"{curr.back_count - prev.back_count} 块牌背 → 暗杠"),
    )


def resolve_opponent_ankan_pair(actor_seat: str, prev: MeldSnapshot,
                                curr: MeldSnapshot, removals, *,
                                t: float, frame: int = -1) -> Event | None:
    """兜底识别牌背没有被切出的对家暗杠。

    侧家暗杠时，竖排的两张国字牌背后有时不会进入 MeldSnapshot，画面只
    留下两张同牌明牌。若其他玩家刚没有打出并移除同一张牌（否则可能是
    吃/碰/明杠），两张新增同牌加上暗手骤缩足以推断暗杠。
    """
    if actor_seat == "self":
        return None
    added, delta = curr.added_since(prev)
    if delta < 2:
        return None
    known = [lab for lab in added.elements() if lab not in ("?", "")]
    if len(known) != 2:
        return None
    bases = {_base(x) for x in known}
    if len(bases) != 1:
        return None
    pai = max(set(known), key=known.count)
    actor = SEAT_TO_ACTOR[actor_seat]
    for rem in removals:
        # 碰和明杠可来自任一家。第三张可能被出牌的手暂时挡住。
        if rem.seat == actor_seat:
            continue
        if _base(rem.pai) == _base(pai) and t - 4.0 <= rem.t <= t + 0.8:
            return None
    return Event(
        kind="ankan", actor=actor, t=t, frame=frame, pai=pai,
        consumed=(pai,) * 4, conf=0.7, source="meld_reader",
        evidence=(f"{actor_seat} 副露区出现两张 {pai} 明牌且暗手骤缩，"
                  "其他牌河没有对应移除 → 推断暗杠（牌背未切出）"),
    )


def resolve_opponent_kakan(actor_seat: str, prev: MeldSnapshot,
                           curr: MeldSnapshot, *, t: float,
                           frame: int = -1) -> Event | None:
    """副露区新增 1 块、且此前已有同牌名三张明牌 → 别家加杠。"""
    if actor_seat == "self":
        return None
    added, delta = curr.added_since(prev)
    if delta != 1:
        return None
    prev_known = [x.label for x in prev.tiles if x.known]
    known_added = [lab for lab in added.elements() if lab != "?"]
    if len(known_added) == 1:
        pai = known_added[0]
    elif not known_added:
        # 新块被识别为牌背/低置信度时，用此前恰好三张同牌名的至多一个
        # 候选来反推；如果有多个候选就保持保守。
        candidates = {
            _base(lab) for lab in prev_known
            if sum(1 for x in prev_known if _base(x) == _base(lab)) == 3}
        if len(candidates) != 1:
            return None
        pai = next(iter(candidates))
    else:
        return None
    existing = [lab for lab in prev_known if _base(lab) == _base(pai)]
    if len(existing) < 3:
        return None
    return Event(
        kind="kakan", actor=SEAT_TO_ACTOR[actor_seat], t=t, frame=frame,
        pai=pai, consumed=tuple(existing[:3]), conf=0.85,
        source="meld_reader",
        evidence=(f"{actor_seat} 副露区新增 1 块，已有 3 张 "
                  f"{_base(pai)} 明牌 → 加杠"),
    )
