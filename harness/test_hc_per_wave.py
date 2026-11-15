"""Test of the h_count_per_wave field in the summary (run.hc_per_wave): python3 harness/test_hc_per_wave.py in brotato-botplayer/harness.

Until 8.11 the expression dict(hc_waves, **{wave: ...}) with an int wave raised TypeError at the end of every helper game
(summary.json was not created). Covers finished waves, the current one, string keys, JSON and a policy without the counter.
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402

live = collections.Counter({"helper": 10, "heur2: no target": 3})
base = collections.Counter({"helper": 4, "heur2: no target": 3})
out = run.hc_per_wave({1: {"helper": 2}, 2: {"helper": 2}}, 3, live, base)
assert out == {"1": {"helper": 2}, "2": {"helper": 2}, "3": {"helper": 6}}, out
json.dumps(out)
assert run.hc_per_wave({}, None, collections.Counter(), collections.Counter()) == {}
assert run.hc_per_wave({}, 1, collections.Counter({"helper": 1}), collections.Counter()) == {"1": {"helper": 1}}
assert run.hc_per_wave({}, None, None, collections.Counter()) is None
print("OK")
