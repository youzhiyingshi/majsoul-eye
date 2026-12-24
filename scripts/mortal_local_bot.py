"""用隔离的 Python 3.12 + 预编译 libriichi 运行本地 Mortal 推理。

这个脚本只负责 stdin/stdout 的 mjai 行协议，和官方 ``mortal.py`` 的接口一致：

    python mortal_local_bot.py <player_id>

它使用 ``.vendor/mortal-akagi`` 里的模型定义、预编译扩展和权重；
项目默认 Python 3.13 环境不加载这些二进制。启动脚本用
``scripts\\mortal_local.cmd``，不要求用户手工切 Python。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VENDOR = Path(os.environ.get("MAJSOUL_EYE_MORTAL_VENDOR",
                             REPO / ".vendor" / "mortal-akagi"))


def _build_from_weight(model, torch, weight_path: Path, player_id: int):
    """加载指定权重；兼容带 config 的 Akagi 权重和无 config 的 v4 推理权重。"""
    state = torch.load(weight_path, map_location="cpu", weights_only=False)
    cfg = state.get("config")
    if cfg is None:
        # Mortal-S42 的公开推理权重去掉了训练元数据，需要从张量形状恢复
        # 网络规模；DQN 的 net.weight 是 v4 的判别特征。
        dqn_state = state.get("current_dqn") or {}
        if "net.weight" not in dqn_state:
            raise RuntimeError("权重缺少 config，且不是可推断结构的 Mortal v4 权重")
        version = 4
        first = state["mortal"].get("encoder.net.0.weight")
        if first is None:
            raise RuntimeError("权重缺少 encoder.net.0.weight")
        conv_channels = int(first.shape[0])
        block_ids = []
        for key in state["mortal"]:
            parts = key.split(".")
            if len(parts) > 3 and parts[0] == "encoder" and parts[2].isdigit() \
                    and parts[3].startswith("res_unit"):
                block_ids.append(int(parts[2]))
        num_blocks = max(block_ids) if block_ids else 0
        if conv_channels <= 0 or num_blocks <= 0:
            raise RuntimeError("无法从权重推断 conv_channels / num_blocks")
        cfg = {"control": {"version": version},
               "resnet": {"conv_channels": conv_channels,
                          "num_blocks": num_blocks}}
    version = int(cfg.get("control", {}).get("version", 1))
    resnet = cfg.get("resnet", {})
    conv_channels = int(resnet["conv_channels"])
    num_blocks = int(resnet["num_blocks"])

    brain = model.Brain(version=version, conv_channels=conv_channels,
                        num_blocks=num_blocks).eval()
    dqn = model.DQN(version=version).eval()
    brain.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])
    engine = model.MortalEngine(
        brain, dqn, is_oracle=False, version=version,
        device=torch.device("cpu"), enable_amp=False,
        enable_quick_eval=False, enable_rule_based_agari_guard=True,
        name="mortal",
    )
    return engine


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    if len(sys.argv) < 2:
        print("用法：mortal_local_bot.py <player_id 0..3>", file=sys.stderr)
        return 2
    try:
        player_id = int(sys.argv[1])
    except ValueError:
        print("player_id 必须是 0..3", file=sys.stderr)
        return 2
    if player_id not in range(4):
        print("player_id 必须是 0..3", file=sys.stderr)
        return 2
    # 实时 Session 需要“每个事件一个应答”的确定性协议。这个可选模式对
    # 不可行动事件也输出 {"type":"none"}；默认模式与官方 mortal.py 一致。
    ack_all = "--ack-all" in sys.argv[2:]

    if not VENDOR.exists():
        print(f"找不到 Mortal 运行目录：{VENDOR}", file=sys.stderr)
        return 2

    # model.py 在导入时会从同目录的 libriichi/ 选择当前 Python ABI 的扩展。
    sys.path.insert(0, str(VENDOR))
    sys.path.insert(0, str(REPO))
    try:
        import model  # type: ignore[import-not-found]
        import torch
        torch.set_num_threads(1)
        from libriichi.state import PlayerState
        from majsoul_eye.mortal.recommendations import annotate, can_call
    except Exception as exc:
        print(f"Mortal 模型环境加载失败：{exc}", file=sys.stderr)
        return 3

    try:
        weight_env = os.environ.get("MAJSOUL_EYE_MORTAL_WEIGHT")
        preferred = REPO / ".vendor" / "mortal-s42.pth"
        if weight_env:
            weight_path = Path(weight_env)
            if not weight_path.is_absolute():
                weight_path = REPO / weight_path
            engine = _build_from_weight(model, torch, weight_path, player_id)
            print(f"使用权重：{weight_path}", file=sys.stderr)
        elif preferred.exists():
            engine = _build_from_weight(model, torch, preferred, player_id)
            print(f"使用权重：{preferred}", file=sys.stderr)
        else:
            engine = model._get_engine()
        bot = model.Bot(engine, player_id)
        state = PlayerState(player_id)
    except Exception as exc:
        print(f"Mortal 模型/权重加载失败：{exc}", file=sys.stderr)
        return 3

    history = []

    def peek_reach():
        # 复用同一组权重，在独立状态中预演立直，不改变实战手牌。
        probe = model.Bot(engine, player_id)
        for item in history:
            probe.react(item, can_act=False)
        result = probe.react(json.dumps({"type": "reach", "actor": player_id}))
        discard = json.loads(result) if result else {}
        return discard.get("pai") if discard.get("type") == "dahai" else None

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            print(f"跳过非法 JSON：{line[:120]}", file=sys.stderr)
            continue
        # libriichi 的 Bot 用自己的 player_id 初始化，start_game 可作为普通
        # 事件交给它；只有真正可行动时 react() 才返回非 None 的 JSON 字符串。
        payload = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        try:
            reaction = bot.react(payload)
        except Exception as exc:
            print(f"react 失败：{exc}", file=sys.stderr)
            return 4
        if event["type"] in ("start_game", "start_kyoku"):
            history.clear()
        history.append(payload)
        try:
            state.update(payload)
            if reaction:
                action = json.loads(reaction)
                annotate(action, event, state, peek_reach)
                reaction = json.dumps(action, separators=(",", ":"))
            elif ack_all and event["type"] == "dahai" and event["actor"] != player_id:
                if can_call(state):
                    reaction = json.dumps(dict(type="none", can_call=True, pai=event["pai"]))
        except Exception as exc:
            print(f"候选建议生成失败，保留原动作：{exc}", file=sys.stderr)
        if reaction:
            sys.stdout.write(reaction + "\n")
            sys.stdout.flush()
        elif ack_all:
            sys.stdout.write('{"type":"none"}\n')
            sys.stdout.flush()
        if event.get("type") == "end_game":
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
