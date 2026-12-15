"""Answer-agreement gates for the device task eval (harvest.json from image_path_harvest.py).

  freeze  For each profile/task whose items are all present: if agreement with fp32 meets DESIGN_BAR and the
          constant-answer control misses the floor 1 - 1.5 (1 - agreement), write that key's floor. A frozen key is
          never rewritten, so a gate cannot be loosened. Exits 1 unless every key is frozen.
  check   Every frozen key must be complete in the harvest with agreement >= its floor. Exits 1 on any miss, or when
          nothing is frozen.

  python code/scripts/image_path_gate.py freeze|check
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESIGN_BAR = 0.85
WIDEN = 1.5


def floor(agreement: float) -> float:
    return round(1 - WIDEN * (1 - agreement), 6)


def freeze(h: dict, gates: dict) -> tuple:
    lines = []
    for key, t in h["eval"].items():
        if key in gates:
            lines.append(f"{key}: already frozen at agreement_min {gates[key]['agreement_min']}, not rewritten")
            continue
        if not t["complete"]:
            lines.append(f"{key}: incomplete ({t['n_done']}/{t['n_expected']} items), not frozen")
        elif t["agreement"] < DESIGN_BAR:
            lines.append(f"{key}: agreement {t['agreement']:.3f} below the design bar {DESIGN_BAR}, not frozen")
        elif t["constant_control_agreement"] >= floor(t["agreement"]):
            lines.append(f"{key}: constant-answer control {t['constant_control_agreement']:.3f} reaches the floor "
                         f"{floor(t['agreement'])}, so the gate does not separate; not frozen")
        else:
            gates[key] = {"agreement_min": floor(t["agreement"]), "frozen_from": t["agreement"], "n": t["n_done"],
                          "rows": t["rows"], "control_answer": t["constant_control_answer"],
                          "control_agreement": t["constant_control_agreement"], "design_bar": DESIGN_BAR}
            lines.append(f"{key}: frozen agreement_min {gates[key]['agreement_min']} from {t['agreement']:.3f} "
                         f"(control {t['constant_control_agreement']:.3f} fails it)")
    return all(k in gates for k in h["eval"]), lines


def check(h: dict, gates: dict) -> tuple:
    if not gates:
        return False, ["no gates frozen"]
    lines, ok = [], True
    for key, g in gates.items():
        t = h["eval"].get(key)
        if not t or not t["complete"]:
            ok = False
            lines.append(f"FAIL {key}: not complete in the harvest")
        elif t["agreement"] < g["agreement_min"]:
            ok = False
            lines.append(f"FAIL {key}: agreement {t['agreement']:.3f} < agreement_min {g['agreement_min']}")
        else:
            lines.append(f"PASS {key}: agreement {t['agreement']:.3f} >= {g['agreement_min']}")
    return ok, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["freeze", "check"])
    ap.add_argument("--harvest", type=Path, default=ROOT / "eval" / "sim" / "image_path" / "harvest.json")
    ap.add_argument("--gates", type=Path, default=ROOT / "eval" / "sim" / "image_path" / "gates.json")
    a = ap.parse_args()
    h = json.loads(a.harvest.read_text())
    gates = json.loads(a.gates.read_text()) if a.gates.exists() else {}
    before = dict(gates)
    ok, lines = (freeze if a.cmd == "freeze" else check)(h, gates)
    if a.cmd == "freeze" and gates != before:
        a.gates.write_text(json.dumps(gates, indent=1) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
