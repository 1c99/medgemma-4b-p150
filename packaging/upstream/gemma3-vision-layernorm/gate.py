"""Gate for code/scripts/check_patch_0002.py: the two asserts that script has carried since its first run, as a pure
function so the host suite can recompute the verdict from the committed metrics.

`rows` maps stage (ln1_port, ln1_patched_upstream, ln1_unpatched_upstream) -> metric row with `pcc` and
`bitwise_equal_to_port`.
"""


def verdict(rows: dict) -> dict:
    p, u = rows["ln1_patched_upstream"], rows["ln1_unpatched_upstream"]
    checks = {
        "patched upstream LayerNorm is bitwise equal to the port's": p["bitwise_equal_to_port"] is True,
        "unpatched upstream scores lower PCC than patched": u["pcc"] < p["pcc"],
    }
    return {"event": "verdict", "pass": all(checks.values()), "checks": checks}
