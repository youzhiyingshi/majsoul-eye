"""t29 · 对家副露快照与吃/碰/明杠解析的第一版。"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_failures: list[str] = []


def check(label: str, fn) -> None:
    try:
        ok = fn()
    except Exception:
        print(f"  FAIL  {label}")
        for line in traceback.format_exc().strip().splitlines()[-3:]:
            print(f"        {line}")
        _failures.append(label)
        return
    if ok is False:
        print(f"  FAIL  {label}")
        _failures.append(label)
    else:
        detail = f"  ({ok})" if isinstance(ok, str) else ""
        print(f"  PASS  {label}{detail}")


def main() -> int:
    print("=" * 72)
    print("t29 · 对家副露解析")
    print("=" * 72)

    from majsoul_eye.state.call_stream import resolve_opponent_call
    from majsoul_eye.state.river_tracker import RiverRemoval
    from majsoul_eye.vision.meld_reader import MeldSnapshot

    empty = MeldSnapshot.from_labels("top", [])
    rem_right_e = RiverRemoval("right", 2, "E", 5.0)
    pon_curr = MeldSnapshot.from_labels("top", ["E", "E", "E"])
    pon = resolve_opponent_call("top", empty, pon_curr, rem_right_e)
    check("对家明牌组 E×3 + 右家河 E → 碰",
          lambda: pon is not None and pon.kind == "pon"
          and pon.actor == 2 and pon.target == 1
          and pon.consumed == ("E", "E"))

    chi_curr = MeldSnapshot.from_labels("top", ["2p", "3p", "4p"])
    chi = resolve_opponent_call(
        "top", empty, chi_curr, RiverRemoval("right", 4, "3p", 6.0))
    check("对家明牌组 2p/3p/4p + 右家河 3p → 吃",
          lambda: chi is not None and chi.kind == "chi"
          and chi.target == 1 and chi.consumed == ("2p", "4p"))
    bad_src = resolve_opponent_call(
        "top", empty, chi_curr, RiverRemoval("self", 4, "3p", 6.0))
    check("对家吃只能来自其左家（right）",
          lambda: bad_src is None)
    bad_tiles = resolve_opponent_call(
        "top", empty, MeldSnapshot.from_labels("top", ["2p", "4p", "7s"]),
        RiverRemoval("right", 4, "7s", 6.0))
    check("新增三张不构成碰/吃时返回 None",
          lambda: bad_tiles is None)

    # 明杠：3 张高置信度同牌 + 1 张未知牌，且牌河移除了同牌名
    kan_curr = MeldSnapshot.from_labels("top", ["9s", "9s", "9s"], total=4)
    kan = resolve_opponent_call(
        "top", empty, kan_curr, RiverRemoval("left", 5, "9s", 7.0))
    check("明牌组 9s×3 + 未知 1 块 + 河 9s → 明杠",
          lambda: kan is not None and kan.kind == "daiminkan"
          and kan.target == 3 and kan.consumed == ("9s", "9s", "9s"))

    prev_pon = MeldSnapshot.from_labels("top", ["E", "E", "E"])
    kakan_curr = MeldSnapshot.from_labels("top", ["E", "E", "E", "E"])
    kakan = resolve_opponent_call("top", prev_pon, kakan_curr, None)
    check("加杠（总块数只 +1，无牌河移除）不在此处误判",
          lambda: kakan is None)

    from majsoul_eye.state.call_stream import resolve_opponent_self_kan
    ankan_curr = MeldSnapshot.from_labels("top", ["9s", "9s"], total=4)
    ankan = resolve_opponent_self_kan("top", empty, ankan_curr, t=7.0)
    check("副露区新增 4 块且含牌背 → 对家暗杠",
          lambda: ankan is not None and ankan.kind == "ankan"
          and ankan.actor == 2 and ankan.pai == "9s"
          and ankan.consumed == ("9s",) * 4)
    all_face = MeldSnapshot.from_labels("top", ["9s", "9s", "9s", "9s"])
    check("四块全是明牌时不判为暗杠",
          lambda: resolve_opponent_self_kan(
              "top", empty, all_face, t=7.0) is None)

    from majsoul_eye.state.call_stream import resolve_opponent_kakan
    prev_pon = MeldSnapshot.from_labels("top", ["E", "E", "E"])
    curr_kakan = MeldSnapshot.from_labels("top", ["E", "E", "E", "E"])
    kakan = resolve_opponent_kakan("top", prev_pon, curr_kakan, t=8.0)
    check("已有三张 E + 新增 1 张 E → 对家加杠",
          lambda: kakan is not None and kakan.kind == "kakan"
          and kakan.actor == 2 and kakan.pai == "E"
          and kakan.consumed == ("E", "E", "E"))
    curr_unknown = MeldSnapshot.from_labels("top", ["E", "E", "E"], total=4)
    kakan2 = resolve_opponent_kakan("top", prev_pon, curr_unknown, t=8.0)
    check("新增牌未知时可从唯一的已有刻子反推加杠",
          lambda: kakan2 is not None and kakan2.pai == "E")

    red_curr = MeldSnapshot.from_labels("top", ["5p", "5pr", "5p"])
    red = resolve_opponent_call(
        "top", empty, red_curr, RiverRemoval("right", 6, "5pr", 8.0))
    check("赤五参与碰时仍能识别",
          lambda: red is not None and red.kind == "pon")

    # ---- 真实故障窗口：副露区缺一张 / 横置被叫牌读错 -------------------
    # 左家吃 1m-2m-3m，2m 低置信度成为未知；叫牌 1m 读对。
    unk_chi_curr = MeldSnapshot.from_labels(
        "left", ["3m", "2m"], total=3)
    unk_chi = resolve_opponent_call(
        "left", empty, unk_chi_curr, RiverRemoval("top", 4, "1m", 6.0))
    check("副露区 3m+2m+未知 + 河 1m（2m 未知）→ 吃 1m2m3m",
          lambda: unk_chi is not None and unk_chi.kind == "chi"
          and unk_chi.pai == "1m"
          and sorted(unk_chi.consumed) == ["2m", "3m"]
          and unk_chi.conf < 0.85)

    # 已有 3p 碰，又吃 1m-2m-3m，其中 2m 未知。
    prev_pon3p = MeldSnapshot.from_labels("left", ["3p", "3p", "3p"])
    unk_chi2_curr = MeldSnapshot.from_labels(
        "left", ["3p", "3p", "3p", "1m", "3m"], total=6)
    unk_chi2 = resolve_opponent_call(
        "left", prev_pon3p, unk_chi2_curr,
        RiverRemoval("top", 15, "1m", 828.683))
    check("副露区新增 1m+未知+3m + 河 1m → 吃 1m2m3m",
          lambda: unk_chi2 is not None and unk_chi2.kind == "chi"
          and sorted(unk_chi2.consumed) == ["2m", "3m"])

    # 对家碰 8s，副露区被叫牌一张未知；牌河已确定 8s。
    unk_pon_curr = MeldSnapshot.from_labels("top", ["8s", "8s"], total=3)
    unk_pon = resolve_opponent_call(
        "top", empty, unk_pon_curr, RiverRemoval("right", 1, "8s", 35.609))
    check("副露区 8s×2+未知 + 河 8s → 碰 8s",
          lambda: unk_pon is not None and unk_pon.kind == "pon"
          and unk_pon.pai == "8s"
          and unk_pon.consumed == ("8s", "8s"))

    # 左家吃 4p-5p-6p，横置的 4p 读成 2p；牌河仍给出正确的 4p。
    mis_chi_curr = MeldSnapshot.from_labels("left", ["2p", "5p", "6p"])
    mis_chi = resolve_opponent_call(
        "left", empty, mis_chi_curr, RiverRemoval("top", 12, "4p", 541.51))
    check("横置 4p 读成 2p + 5p/6p → 仍按河 4p 解成吃 4p5p6p",
          lambda: mis_chi is not None and mis_chi.kind == "chi"
          and mis_chi.pai == "4p"
          and sorted(mis_chi.consumed) == ["5p", "6p"])

    mis_chi_s_curr = MeldSnapshot.from_labels("left", ["6m", "5s", "7s"])
    mis_chi_s = resolve_opponent_call(
        "left", empty, mis_chi_s_curr, RiverRemoval("top", 4, "6s", 880.576))
    check("横置 6s 读成 6m + 5s/7s → 仍解成吃 5s6s7s",
          lambda: mis_chi_s is not None and mis_chi_s.kind == "chi"
          and mis_chi_s.pai == "6s"
          and sorted(mis_chi_s.consumed) == ["5s", "7s"])

    # 左家碰东，其中一张被读成南。
    mis_pon_curr = MeldSnapshot.from_labels("left", ["E", "S", "E"])
    mis_pon = resolve_opponent_call(
        "left", empty, mis_pon_curr, RiverRemoval("right", 4, "E", 3109.041))
    check("副露区 E/S/E + 河 E → 仍判为碰 E（忽略一张误读）",
          lambda: mis_pon is not None and mis_pon.kind == "pon"
          and mis_pon.pai == "E" and mis_pon.consumed == ("E", "E")
          and mis_pon.conf < 0.85)

    # 左家碰 2p：被鸣的 2p 在牌河和副露区都被读成 4p，副露区另两张是 2p。
    # 左家不能吃自家的牌，因此“两张 2p + 4p”只能按碰 2p 解释。
    mis_both_curr = MeldSnapshot.from_labels("left", ["2p", "2p", "4p"])
    mis_both = resolve_opponent_call(
        "left", empty, mis_both_curr, RiverRemoval("self", 2, "4p", 1490.54))
    check("牌河/横置牌都误读 4p，副露区两张 2p → 按碰 2p 修正牌名",
          lambda: mis_both is not None and mis_both.kind == "pon"
          and mis_both.actor == 3 and mis_both.target == 0
          and mis_both.pai == "2p"
          and mis_both.consumed == ("2p", "2p")
          and "4p" in mis_both.evidence)

    # 多个合法顺子解释时保持保守，不能瞎猜。
    amb_curr = MeldSnapshot.from_labels("top", ["2m", "3m", "5m"])
    ambiguous = resolve_opponent_call(
        "top", empty, amb_curr, RiverRemoval("right", 6, "4m", 10.0))
    check("可同时吃 2m3m4m / 3m4m5m 时返回 None",
          lambda: ambiguous is None)

    amb_pon_curr = MeldSnapshot.from_labels("left", ["1m", "1m", "3m"])
    ambiguous_pon = resolve_opponent_call(
        "left", empty, amb_pon_curr, RiverRemoval("top", 6, "1m", 10.0))
    check("1m/1m/3m 既可能碰 1m 也可能吃 1m2m3m 时返回 None",
          lambda: ambiguous_pon is None)

    # 真实画面：150 秒录像首次对家副露后的副露区快照。
    frame = ROOT / "out" / "meld_probe_10.2.png"
    if frame.exists():
        from PIL import Image
        from majsoul_eye.vision.meld_reader import read_meld_snapshot

        snap = read_meld_snapshot(Image.open(frame).convert("RGB"), "top")
        real_kan = resolve_opponent_call(
            "top", empty, snap, RiverRemoval("left", 0, "9s", 10.0))
        check("真实帧快照读出 4 块；假设河 9s 时可解析为明杠",
              lambda: snap.total == 4 and real_kan is not None
              and real_kan.kind == "daiminkan")
    else:
        print("  SKIP  缺少 out/meld_probe_10.2.png")

    # 真实画面：上家的吃 5m-6m-7m，叫牌 7m 横置、其余牌倒置。
    chi_frame = ROOT / "tests" / "fixtures" / "real_top_chi_349.jpg"
    if chi_frame.exists():
        from PIL import Image
        from majsoul_eye.vision.meld_reader import read_meld_snapshot

        snap_chi = read_meld_snapshot(
            Image.open(chi_frame).convert("RGB"), "top")
        chi_ev = resolve_opponent_call(
            "top", empty, snap_chi, RiverRemoval("right", 0, "7m", 345.8))
        check("真实上家副露经旋转后识别 5m-6m-7m 吃",
              lambda: snap_chi.total == 3
              and sorted(snap_chi.known_counts.elements())
              == ["5m", "6m", "7m"] and chi_ev is not None
              and chi_ev.kind == "chi"
              and sorted(chi_ev.consumed) == ["5m", "6m"])
    else:
        print("  SKIP  缺少 tests/fixtures/real_top_chi_349.jpg")

    # 真实画面：左家的吃 7m-8m-9m，侧向透视使 7m 置信度偏低。
    left_frame = ROOT / "tests" / "fixtures" / "real_left_chi_361.jpg"
    if left_frame.exists():
        from PIL import Image
        from majsoul_eye.vision.meld_reader import read_meld_snapshot

        snap_left = read_meld_snapshot(
            Image.open(left_frame).convert("RGB"), "left")
        left_ev = resolve_opponent_call(
            "left", empty, snap_left, RiverRemoval("top", 0, "8m", 360.15))
        check("真实左家副露经透视阈值调整识别 7m-8m-9m 吃",
              lambda: snap_left.total == 3
              and sorted(snap_left.known_counts.elements())
              == ["7m", "8m", "9m"] and left_ev is not None
              and left_ev.kind == "chi"
              and sorted(left_ev.consumed) == ["7m", "9m"])
    else:
        print("  SKIP  缺少 tests/fixtures/real_left_chi_361.jpg")

    # 侧家暗杠只有两张同牌明牌、牌背没切出时，结合上游牌河无移除兜底。
    from majsoul_eye.state.call_stream import resolve_opponent_ankan_pair
    pair_curr = MeldSnapshot.from_labels("left", ["W", "W"], total=3)
    ankan_ev = resolve_opponent_ankan_pair(
        "left", empty, pair_curr, [], t=507.6)
    check("两张同牌明牌且上游无移除 → 推断暗杠",
          lambda: ankan_ev is not None and ankan_ev.kind == "ankan"
          and ankan_ev.pai == "W" and ankan_ev.actor == 3)
    with_removal = RiverRemoval("top", 0, "W", 507.5)
    check("上游出现同牌移除时不误判暗杠",
          lambda: resolve_opponent_ankan_pair(
              "left", empty, pair_curr, [with_removal], t=507.6) is None)

    ankan_plus_chi_prev = MeldSnapshot.from_labels("left", ["W", "W"], total=3)
    ankan_plus_chi_curr = MeldSnapshot.from_labels(
        "left", ["W", "W", "3m", "4m", "5m"])
    follow_chi = resolve_opponent_call(
        "left", ankan_plus_chi_prev, ankan_plus_chi_curr,
        RiverRemoval("top", 1, "5m", 515.6))
    check("暗杠后总增量偏小时仍能按已知三张解析吃",
          lambda: follow_chi is not None and follow_chi.kind == "chi"
          and sorted(follow_chi.consumed) == ["3m", "4m"])

    # 真实画面：右家对自己 7s 吃 5s-6s-7s。270° 基准下 6s 正确，
    # 但错误角度会把它读成 8s 且置信度更高。
    right_frame = ROOT / "tests" / "fixtures" / "real_right_chi_156.jpg"
    if right_frame.exists():
        from PIL import Image
        from majsoul_eye.vision.meld_reader import read_meld_snapshot

        snap_right = read_meld_snapshot(
            Image.open(right_frame).convert("RGB"), "right")
        right_prev = MeldSnapshot.from_labels(
            "right", ["7m", "6m", "8m", "3p", "2p", "1p"])
        right_ev = resolve_opponent_call(
            "right", right_prev, snap_right,
            RiverRemoval("self", 1, "7s", 153.5))
        check("右家真实吃牌基准朝向优先，读成 5s-6s-7s",
              lambda: snap_right.known_counts.get("6s") == 1
              and snap_right.known_counts.get("8s", 0) == 0
              and right_ev is not None and right_ev.kind == "chi"
              and sorted(right_ev.consumed) == ["5s", "6s"])
    else:
        print("  SKIP  缺少 tests/fixtures/real_right_chi_156.jpg")

    # 真实画面：右家吃自家 4p（2p-3p-4p），横置 4p 在基准 270° 下被读成 2p。
    right281 = ROOT / "tests" / "fixtures" / "real_right_chi_281.png"
    if right281.exists():
        from PIL import Image
        from majsoul_eye.vision.meld_reader import read_meld_snapshot

        snap_281 = read_meld_snapshot(
            Image.open(right281).convert("RGB"), "right")
        ev_281 = resolve_opponent_call(
            "right", empty, snap_281,
            RiverRemoval("self", 20, "4p", 279.3))
        check("右家真实吃 2p-3p-4p 能读出横置 4p",
              lambda: snap_281.total == 3
              and sorted(snap_281.known_counts.elements())
              == ["2p", "3p", "4p"] and ev_281 is not None
              and ev_281.kind == "chi"
              and sorted(ev_281.consumed) == ["2p", "3p"])
    else:
        print("  SKIP  缺少 tests/fixtures/real_right_chi_281.png")

    # 真实故障帧：对家暗杠 1m。副露区是标定最大范围，与对家手牌重叠；
    # 手牌左侧的白色棱边被多切成两张“牌”，必须在快照里剔除。暗杠两端
    # 牌背没补出来时只剩 2 张明牌，旧版 <3 会直接丢掉整块副露。
    ankan_frame = ROOT / "tests" / "fixtures" / "real_top_ankan_610.jpg"
    if ankan_frame.exists():
        from PIL import Image
        from majsoul_eye.vision.meld_reader import read_meld_snapshot

        ankan_im = Image.open(ankan_frame).convert("RGB")
        raw_snap = read_meld_snapshot(ankan_im, "top")
        clean_snap = read_meld_snapshot(
            ankan_im, "top", hand_boxes=[(731, 9, 1332, 107)])
        check("暗杠快照剔除手牌棱边后只剩两张 1m 明牌",
              lambda: clean_snap.total == 2
              and sorted(clean_snap.known_counts.elements()) == ["1m", "1m"])
        ankan_ev = resolve_opponent_ankan_pair(
            "top", empty, clean_snap, [], t=610.612)
        check("两张同牌明牌 + 无上游移除 → 解析为暗杠 1m",
              lambda: ankan_ev is not None and ankan_ev.kind == "ankan"
              and ankan_ev.actor == 2 and ankan_ev.pai == "1m")
        check("不剔除手牌棱边的旧路径无法唯一确定暗杠",
              lambda: resolve_opponent_ankan_pair(
                  "top", empty, raw_snap, [], t=610.612) is None)
    else:
        print("  SKIP  缺少 tests/fixtures/real_top_ankan_610.jpg")

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
