"""Offline replay of shop decisions on messages from a game (msgs.jsonl.gz from run.py --dump-msgs, in BotPlayer.exe ).

A fresh shop policy (default solo) receives meta, start, shop, upgrade and item_box from the game in order, as in run.py
(danger and d6 from meta, team_n from the player count, coop_index), and the replies are compared with the decisions saved in
steps.jsonl.gz of that game. The harness is chosen by HARNESS (directory with policies.py), so the same recording can be run through the
release code and through the series code (e.g. a copy ):
  HARNESS=/h python3 shop_replay.py RUN_DIR [RUN_DIR ...]
Prints JSON: number of decisions, matching the recording, first divergences (wave, recorded action, replay action).
"""
import gzip
import json
import os
import sys

sys.path.insert(0, os.environ.get("HARNESS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness")))
import policies  # noqa: E402

KINDS = ("shop", "upgrade", "item_box")


def replay(run_dir, shop_name="solo"):
    with gzip.open(os.path.join(run_dir, "msgs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        msgs = [json.loads(x) for x in fh]
    with gzip.open(os.path.join(run_dir, "steps.jsonl.gz"), "rt", encoding="utf-8") as fh:
        rec = [r for r in (json.loads(x) for x in fh) if r.get("t") in KINDS]
    meta = next((m for m in msgs if m.get("type") == "meta"), {})
    danger = int(meta.get("danger", 6))
    shop = policies.SHOP[shop_name](0, danger=danger)
    if hasattr(shop, "d6"):
        shop.d6 = danger >= 5
        shop.K_DPS = 1.0 if shop.d6 else policies.weapon_value.K_DPS
    if hasattr(shop, "team_n") and meta.get("players"):
        shop.team_n = int(meta["players"])
    if hasattr(shop, "coop_index"):
        shop.coop_index(meta.get("cpu_index"))
    out = {"run": os.path.basename(os.path.normpath(run_dir)), "n": 0, "same": 0, "diff": []}
    i = 0
    for m in msgs:
        t = m.get("type")
        if t not in KINDS:
            continue
        got = shop.shop(m) if t == "shop" else shop.upgrade(m) if t == "upgrade" else shop.item_box(m)
        want = rec[i]["reply"] if i < len(rec) else None
        i += 1
        out["n"] += 1
        if got == want:
            out["same"] += 1
        elif len(out["diff"]) < 10:
            out["diff"].append({"t": t, "wave": m.get("inv", {}).get("wave"), "want": want, "got": got})
    out["steps_records"] = len(rec)
    return out


if __name__ == "__main__":
    print(json.dumps([replay(d) for d in sys.argv[1:]], ensure_ascii=False))
