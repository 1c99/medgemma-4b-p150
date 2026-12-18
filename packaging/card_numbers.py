"""Every number of the card's performance and limitations, read from committed result files.

    .venv/bin/python packaging/card_numbers.py           # print the card tables, write packaging/CARD_SOURCES.md
    .venv/bin/python packaging/card_numbers.py --write   # also splice them into tt-model.yaml's card
    .venv/bin/python packaging/card_numbers.py --check   # exit 1 unless tt-model.yaml's card carries these numbers

Not shipped. Sources: eval/results_fp32_cpu.json (fp32 CPU, phase 1), eval/sim/*.json and eval/sim/runs/*.jsonl
(ttsim), packaging/evidence/sim_tt.*.smoke.json (the tt server run), code/tt_medgemma/tests/*.gates.json, and the
p150 runs: packaging/evidence/p150/wavefive-r7-9700x/ (the WAVEFIVE test PC; speed under its speed/). The `accurate`
columns of the p150 tables read accurate-fix-2026-12-17/ under it: the accurate row of commit adfb639, measured
2026-12-17 (the 2026-12-11 accurate files measured the old row and only feed the before/after speed table).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "eval/sim/runs"
PCC_GATES = json.loads((ROOT / "code/tt_medgemma/tests/test_pcc_device.gates.json").read_text())["gates"]
DECODE_GATES_FILE = "code/tt_medgemma/tests/test_decode_device.gates.json"
DECODE_GATES = json.loads((ROOT / DECODE_GATES_FILE).read_text())["gates"]
CHAIN_GATES_FILE = "code/tt_medgemma/tests/test_vision_chain_device.gates.json"
CHAIN_GATES = json.loads((ROOT / CHAIN_GATES_FILE).read_text())["gates"] if (ROOT / CHAIN_GATES_FILE).exists() else {}
E2E = json.loads((ROOT / "code/tt_medgemma/tests/test_e2e_device.gates.json").read_text())["gates"]
SAMPLE = "vqa_rad_test_0000"
sources = []  # (number as printed, file, key)


def cite(text: str, file: str, key: str) -> str:
    sources.append((text, file, key))
    return text


def stage_row(run: str, stage: str, rows: str = "all") -> dict:
    for line in (RUNS / f"{run}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("stage") == stage and r.get("rows", "all") == rows:
            return r
    raise KeyError(f"{run}: {stage} ({rows})")


def pcc(run: str, stage: str, digits: int = 6) -> str:
    return cite(f"{stage_row(run, stage)['pcc']:.{digits}f}", f"eval/sim/runs/{run}.jsonl", f"{stage} rows=all pcc")


def gate(profile: str, mode: str, stage: str) -> str:
    v = PCC_GATES[profile][mode][f"{SAMPLE}|{stage}|all"]["pcc_min"]
    return cite(f"{v:.5f}", "code/tt_medgemma/tests/test_pcc_device.gates.json", f"{profile}.{mode}.{SAMPLE}|{stage}|all.pcc_min")


def fp32_metric(split: str, task: str, key: str, n_key: str, fmt: str, f: str = "eval/results_fp32_cpu.json") -> tuple:
    m = json.loads((ROOT / f).read_text())["splits"][split][task]["metrics"]
    return cite(format(m[key], fmt), f, f"splits.{split}.{task}.metrics.{key}"), cite(str(m[n_key]), f, f"splits.{split}.{task}.metrics.{n_key}")


def e2e(key: str) -> tuple:
    g = E2E[key]
    f = "code/tt_medgemma/tests/test_e2e_device.gates.json"
    return cite(f"{g['value_at_freeze']:.2f}", f, f"gates.{key}.value_at_freeze (sources {g['sources']})"), \
        cite(str(g["n"]), f, f"gates.{key}.n")


def accuracy_table() -> str:
    rows = ["| eval | split | this package, fast (ttsim) | this package, accurate (ttsim) | fp32 CPU reference | N |",
            "| --- | --- | --- | --- | --- | --- |"]
    for split, label in (("gate", "gate"), ("heldout", "held-out")):
        for task, key, n_key, name, fmt in (
                ("vqa_rad", "closed_accuracy", "n_closed", "VQA-RAD test, closed (yes/no) accuracy", ".3f"),
                ("vqa_rad", "open_token_f1", "n_open", "VQA-RAD test, open-question token F1", ".3f"),
                ("medqa", "accuracy", "n", "MedQA 4-option accuracy (letter scoring)", ".2f")):
            v, n = fp32_metric(split, task, key, n_key, fmt)
            rows.append(f"| {name} | {label} | not run | not run | {v} | {n} |")
    for key, split, name in (("gate.answer_agreement", "gate", "Answer agreement with fp32 CPU (MedQA letter, VQA-RAD closed)"),
                             ("heldout.answer_agreement", "held-out", "Answer agreement with fp32 CPU (MedQA letter)")):
        if key in E2E:
            v, n = e2e(key)
            rows.append(f"| {name} | {split} | {v} | not run | – | {n} |")
        else:
            rows.append(f"| {name} | {split} | not run | not run | – | 0 |")
    if "sample.first_token_match" in E2E:
        v, n = e2e("sample.first_token_match")
        acc = ROOT / "packaging/evidence/sim_tt.accurate.smoke.json"
        if acc.is_file():
            f = "packaging/evidence/sim_tt.accurate.smoke.json"
            a = cite(f"{json.loads(acc.read_text())['reference_metrics']['first_token_match']:.2f}", f,
                     "reference_metrics.first_token_match (text_question, through the server)")
            rows.append(f"| First generated token = fp32 CPU, shipped samples (text sample through the server; image sample through "
                        f"the evaluation script on the chained run's device vision features) | sample | {v} | – | – | {n} |")
            rows.append(f"| First generated token = fp32 CPU, text sample through the server | sample | – | {a} | – | 1 |")
        else:
            rows.append(f"| First generated token = fp32 CPU, shipped samples | sample | {v} | not run | – | {n} |")
    rows += decode_rows()
    rows.append(f"| Last-token logits PCC vs fp32 CPU, whole forward from pixels | sample | "
                f"{pcc('decoder_e2e_fast_image_vqa', 'prefill.logits_last', 4)} | not run | 1 | 1 |")
    rows.append(f"| Last-token logits PCC vs fp32 CPU, 34-layer prefill from fp32 image features | sample | "
                f"{pcc('decoder_chain_fast_image_vqa', 'prefill.logits_last', 4)} | "
                f"{pcc('decoder_chain_accurate_image_vqa', 'prefill.logits_last', 4)} | 1 | 1 |")
    return "\n".join(rows)


def decode_run(run: str) -> list[dict] | None:
    """A finished run's records (it wrote its `done` event), or None when it was not run or did not finish."""
    f = RUNS / f"{run}.jsonl"
    recs = [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else []
    return recs if any(r.get("event") == "done" for r in recs) else None


def decode_cells(sample: str, profile: str) -> tuple[str, str]:
    """(lowest decode-step logits PCC, top-1 agreement k/n over the decode steps) of decode_<profile>_<sample>."""
    run = f"decode_{profile}_{sample}"
    recs = decode_run(run)
    if recs is None:
        return "not run", "not run"
    f = f"eval/sim/runs/{run}.jsonl"
    steps = [r for r in recs if r.get("stage", "").startswith("decode.step")]
    agree = [r for r in recs if r.get("event") == "logits" and r["for_stage"].startswith("decode.step")]
    prefill = [r for r in recs if r.get("event") == "logits" and r["for_stage"] == "prefill.logits_last"]
    lo = min(steps, key=lambda r: r["pcc"])
    top1 = cite(f"{sum(e['top1_agree'] for e in agree)}/{len(agree)}", f, "event=logits top1_agree over decode steps")
    if not all(e["top1_agree"] for e in prefill):
        both = agree + prefill
        top1 += " (prefill top-1 missed; " + cite(f"{sum(e['top1_agree'] for e in both)}/{len(both)}", f,
                                                  "event=logits top1_agree over prefill and decode steps") + " incl. prefill)"
    return cite(f"{lo['pcc']:.4f}", f, f"min over decode.stepNN.logits pcc ({lo['stage']})"), top1


def server_tokens(stem: str) -> str:
    f = ROOT / f"packaging/evidence/decode/{stem}.smoke.json"
    if not f.is_file():
        return "not run"
    m = json.loads(f.read_text())["reference_metrics"]
    return cite(f"{m['all_tokens_match']}".lower(), f"packaging/evidence/decode/{stem}.smoke.json",
                f"reference_metrics.all_tokens_match ({m['tokens']} tokens)")


def decode_rows() -> list[str]:
    rows = []
    for sample, label in (("text", "text prompt (MedQA test row 0, 221 tokens)"),
                          ("cxr", "image prompt (chest X-ray, 282 tokens, fp32 image features; the served request "
                                  "with the device tower differs at token 1, see the server row)")):
        (fp, fa), (tp, ta) = decode_cells(sample, "fast"), decode_cells(sample, "accurate")
        rows.append(f"| KV-cache decode, 8 steps after one prefill fed the fp32 greedy tokens, lowest per-step logits PCC vs fp32 CPU, {label} | "
                    f"sample | {fp} | {tp} | 1 | 1 prompt, 8 steps |")
        rows.append(f"| KV-cache decode, 8 steps after one prefill from fp32 inputs, fed the fp32 greedy tokens, top-1 token = "
                    f"fp32 CPU, {label} | sample | {fa} | {ta} | – | 1 prompt, 8 steps |")
    lp, la = decode_cells("long_text", "fast")
    label = "past the 1024-token sliding window (text prompt, 1497 tokens, all 34 layers)"
    rows.append(f"| KV-cache decode, 3 steps fed the fp32 greedy tokens, lowest per-step logits PCC vs fp32 CPU, {label} | "
                f"sample | {lp} | not run | 1 | 1 prompt, 3 steps |")
    rows.append(f"| KV-cache decode, 3 steps, top-1 token = fp32 CPU, {label} | sample | {la} | not run | – | 1 prompt, 3 steps |")
    rows.append(f"| Every generated token = fp32 CPU greedy, server, 8 new tokens (text_long; chest X-ray with the device "
                f"vision tower) | sample | {server_tokens('sim_tt.fast.text_long')} / {server_tokens('sim_tt.fast.cxr')} | "
                f"{server_tokens('sim_tt.accurate.text_long')} / not run | – | 2 requests fast, 1 accurate, 8 tokens each |")
    return rows


def stage_table() -> str:
    rows = ["| stage | PCC gate | fast (ttsim) | accurate (ttsim) | N |", "| --- | --- | --- | --- | --- |"]
    teacher = {"fast": {"vision": ["vision_teacher_fast_vqa"], "decoder": ["decoder_teacher_fast_image_vqa", "decoder_teacher_fast_late_image_vqa"]},
               "accurate": {"vision": ["vision_teacher_accurate_vqa", "vision_teacher_accurate_late_vqa"],
                            "decoder": ["decoder_teacher_accurate_image_vqa", "decoder_teacher_accurate_late_image_vqa"]}}

    def find(profile, stage):
        for run in teacher[profile]["vision" if stage.startswith(("vision", "mm_")) else "decoder"]:
            try:
                stage_row(run, stage)
                return run
            except KeyError:
                continue
        raise KeyError(stage)

    for stage in ("vision.embeddings", "vision.layer00", "vision.layer26", "vision.post_layernorm", "mm_projector",
                  "decoder.layer00", "decoder.layer33", "prefill.logits_last"):
        g = f"{gate('fast', 'teacher', stage)} / {gate('accurate', 'teacher', stage)}" \
            if f"{SAMPLE}|{stage}|all" in PCC_GATES["accurate"]["teacher"] else "–"
        rows.append(f"| {stage}, one stage on fp32 inputs | {g} | {pcc(find('fast', stage), stage)} | "
                    f"{pcc(find('accurate', stage), stage)} | 1 |")
    rows.append(f"| prefill.logits_last, 34 layers chained from fp32 image features | "
                f"{gate('fast', 'chain', 'prefill.logits_last')} / {gate('accurate', 'chain', 'prefill.logits_last')} | "
                f"{pcc('decoder_chain_fast_image_vqa', 'prefill.logits_last')} | "
                f"{pcc('decoder_chain_accurate_image_vqa', 'prefill.logits_last')} | 1 |")
    rows.append(f"| prefill.logits_last, whole forward from pixels | {gate('fast', 'chain-e2e', 'prefill.logits_last')} / – | "
                f"{pcc('decoder_e2e_fast_image_vqa', 'prefill.logits_last')} | not run | 1 |")
    acc_chain = decode_run("vision_chain_accurate_vqa") is not None
    for stage, label in (("vision.post_layernorm", "vision.post_layernorm, 27 blocks chained from pixels"),
                         ("mm_projector", "mm_projector, 27 blocks chained from pixels (the decoder's image input)")):
        acc = pcc("vision_chain_accurate_vqa", stage) if acc_chain else "not completed"
        g = CHAIN_GATES.get("accurate", {}).get("chain", {}).get(f"{SAMPLE}|{stage}|all")
        g = "none" if g is None else "none / " + cite(f"{g['pcc_min']:.5f}", CHAIN_GATES_FILE,
                                                      f"accurate.chain.{SAMPLE}|{stage}|all.pcc_min")
        rows.append(f"| {label} | {g} | {pcc('vision_chain_fast_vqa', stage)} | {acc} | 1 |")
    return "\n".join(rows)


def negative_controls() -> str:
    """Each control run: the gate it misses by the most (lowest pcc - pcc_min over its stages and row sets)."""
    out = []
    for run, profile, mode, label in (
            ("negctl_vision_teacher_fast_perturbed", "fast", "teacher", "perturbed vision weights, fast"),
            ("negctl_vision_teacher_accurate_perturbed", "accurate", "teacher", "perturbed vision weights, accurate"),
            ("negctl_decoder_teacher_fast_perturbed", "fast", "teacher", "perturbed decoder weights, fast"),
            ("negctl_decoder_teacher_accurate_perturbed", "accurate", "teacher", "perturbed decoder weights, accurate"),
            ("negctl_vision_chain_accurate_perturbed", "accurate", "vision-chain",
             "perturbed vision weights, accurate, chained from pixels"),
            ("decoder_chain_fast_causal_vqa", "fast", "chain", "causal image-token mask, fast"),
            ("decoder_chain_accurate_causal_vqa", "accurate", "chain", "causal image-token mask, accurate"),
            ("negctl_decode_fast_text_pos1", "fast", "decode", "KV decode written one position late (cache slot and RoPE), fast"),
            ("negctl_decode_accurate_text_pos1", "accurate", "decode",
             "KV decode written one position late (cache slot and RoPE), accurate")):
        gates, gates_file = (DECODE_GATES, DECODE_GATES_FILE) if mode == "decode" else \
            (CHAIN_GATES, CHAIN_GATES_FILE) if mode == "vision-chain" else \
            (PCC_GATES, "code/tt_medgemma/tests/test_pcc_device.gates.json")
        mode = "chain" if mode == "vision-chain" else mode
        worst = None
        for line in (RUNS / f"{run}.jsonl").read_text().splitlines():
            r = json.loads(line)
            g = gates[profile][mode].get(f"{r.get('sample', SAMPLE)}|{r.get('stage')}|{r.get('rows', 'all')}")
            if g and (worst is None or r["pcc"] - g["pcc_min"] < worst[0]):
                worst = (r["pcc"] - g["pcc_min"], r, g)
        _, r, g = worst
        f = f"eval/sim/runs/{run}.jsonl"
        out.append(f"{label}: {r['stage']} ({r['rows']} rows) "
                   f"{cite(format(r['pcc'], '.6f'), f, r['stage'] + ' rows=' + r['rows'] + ' pcc')} against the gate "
                   f"{cite(format(g['pcc_min'], '.5f'), gates_file, profile + '.' + mode + '.' + r['sample'] + '|' + r['stage'] + '|' + r['rows'] + '.pcc_min')}")
    return "; ".join(out)


def limitation_numbers() -> dict:
    e2e_run = stage_row("decoder_e2e_fast_image_vqa", "prefill.logits_last")
    top = next(json.loads(x) for x in (RUNS / "decoder_e2e_fast_image_vqa.jsonl").read_text().splitlines()
               if json.loads(x).get("event") == "logits")
    f = "eval/sim/runs/decoder_e2e_fast_image_vqa.jsonl"
    shortfall = sorted(PCC_GATES[p]["teacher"][f"{SAMPLE}|decoder.layer00|{rows}"]["pcc_min"]
                       - stage_row(f"negctl_decoder_teacher_{p}_perturbed", "decoder.layer00", rows)["pcc"]
                       for p in ("fast", "accurate") for rows in ("all", "image", "text"))
    negf = "eval/sim/runs/negctl_decoder_teacher_{fast,accurate}_perturbed.jsonl + test_pcc_device.gates.json"
    return {
        "top5_overlap": cite(f"{top['top5_overlap']} of 5", f, "event=logits top5_overlap"),
        "negctl_shortfall_min": cite(f"{shortfall[0]:.6f}", negf,
                                     "min over profiles and rows {all,image,text} of pcc_min - pcc, decoder.layer00"),
        "negctl_shortfall_max": cite(f"{shortfall[-1]:.6f}", negf,
                                     "max over profiles and rows {all,image,text} of pcc_min - pcc, decoder.layer00"),
        "params": cite("4.3B", "code/tt_medgemma/weights.py", "PARAM_COUNT_4B = 4_300_079_472"),
        "vision_chain_post_ln": pcc("vision_chain_fast_vqa", "vision.post_layernorm", 3),
        "logits_max_abs": cite(f"{e2e_run['max_abs']:.2f}", "eval/sim/runs/decoder_e2e_fast_image_vqa.jsonl",
                               "prefill.logits_last rows=all max_abs"),
        "golden_absmax": cite(f"{e2e_run['golden_absmax']:.1f}", "eval/sim/runs/decoder_e2e_fast_image_vqa.jsonl",
                              "prefill.logits_last rows=all golden_absmax"),
    }


P150 = "packaging/evidence/p150/wavefive-r7-9700x"
ACC = f"{P150}/accurate-fix-2026-12-17"  # the accurate row of adfb639, measured on 2026-12-17


def proot(profile: str) -> str:
    """Evidence root of a profile's p150 rows: `accurate` changed on 2026-12-17 (adfb639) and was re-measured."""
    return ACC if profile == "accurate" else P150


def _speed_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("speed_table", ROOT / "code/scripts/speed_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def p150_speed_table(profile: str, f: str = "", label: str = "") -> str:
    """speed_table.py --render of <P150>/speed/p150_<profile>.jsonl (latest record per row), cited."""
    st, f = _speed_module(), f or f"{proot(profile)}/speed/p150_{profile}.jsonl"
    records = [json.loads(x) for x in (ROOT / f).read_text().splitlines() if x.strip()]
    latest = {r["row"]: r for r in records if r["profile"] == profile}
    lines = [f"| {label}{profile} profile, batch 1 | value |", "|---|---|"]
    for key, row in st.ROWS.items():
        rec = latest.get(key)
        cell = cite(st.cell(rec), f, f"row={key} (latest record, {rec['time']})") if rec else st.NOT_RUN
        lines.append(f"| {row.label} | {cell} |")
    return "\n".join(lines)


def _p150_eval(profile: str, split: str) -> tuple[dict, dict, str]:
    f = f"{proot(profile)}/eval_full/results_tt_{profile}_{split}.json"
    c = f"{proot(profile)}/eval_full/compare_fp32_vs_tt_{profile}_{split}.json"
    return json.loads((ROOT / f).read_text())["splits"][split], json.loads((ROOT / c).read_text())["splits"][split], f


def p150_eval_table() -> str:
    rows = ["| eval | split | this package, fast (p150) | this package, accurate (p150) | fp32 CPU reference | N |",
            "| --- | --- | --- | --- | --- | --- |"]
    for split, label in (("gate", "gate"), ("heldout", "held-out")):
        res = {p: _p150_eval(p, split) for p in ("fast", "accurate")}
        for task, key, n_key, name, fmt in (
                ("vqa_rad", "closed_accuracy", "n_closed", "VQA-RAD test, closed (yes/no) accuracy", ".3f"),
                ("vqa_rad", "open_token_f1", "n_open", "VQA-RAD test, open-question token F1", ".3f"),
                ("medqa", "accuracy", "n", "MedQA 4-option accuracy (letter scoring)", ".2f")):
            cells = [cite(format(res[p][0][task]["metrics"][key], fmt), res[p][2], f"splits.{split}.{task}.metrics.{key}")
                     for p in ("fast", "accurate")]
            v, n = fp32_metric(split, task, key, n_key, fmt)
            rows.append(f"| {name} | {label} | {cells[0]} | {cells[1]} | {v} | {n} |")
        for task, name in (("medqa", "Answer agreement with fp32 CPU, MedQA letter"),
                           ("vqa_rad", "Answer text = fp32 CPU, VQA-RAD (all 100 questions, exact generated text)")):
            cells = [cite(f"{res[p][1][task]['prediction_agreement']:.2f}",
                          f"{proot(p)}/eval_full/compare_fp32_vs_tt_{p}_{split}.json",
                          f"splits.{split}.{task}.prediction_agreement") for p in ("fast", "accurate")]
            n = cite(str(res["fast"][1][task]["n"]), f"{P150}/eval_full/compare_fp32_vs_tt_fast_{split}.json",
                     f"splits.{split}.{task}.n")
            rows.append(f"| {name} | {label} | {cells[0]} | {cells[1]} | – | {n} |")
    return "\n".join(rows)


def _junit(name: str, where: str = P150) -> str:
    import xml.etree.ElementTree as ET

    f = f"{where}/{name}.xml"
    r = ET.parse(ROOT / f).getroot()
    s = r if r.tag == "testsuite" else r[0]
    n, bad, skip = int(s.get("tests")), int(s.get("failures")) + int(s.get("errors")), int(s.get("skipped", 0))
    if not skip:
        return cite(f"{n - bad}/{n} passed", f, "testsuite tests - failures - errors")
    return cite(f"{n - skip - bad}/{n - skip} passed ({skip} skipped)", f, "testsuite tests - skipped - failures - errors")


def p150_runs_table() -> str:
    reps = {p: json.loads((ROOT / f"{proot(p)}/stage_report.json").read_text())["runs"] for p in ("fast", "accurate")}
    srfs = {p: f"{proot(p)}/stage_report.json" for p in ("fast", "accurate")}
    srf = f"{P150}/stage_report.json`, `{ACC}/stage_report.json"
    mask = {}
    for p in ("fast", "accurate"):
        f = f"{proot(p)}/gemma3-image-mask/check_tt_{p}.jsonl"
        v = [json.loads(x) for x in (ROOT / f).read_text().splitlines() if '"verdict"' in x]
        ok = next(x for x in v if x["variant"] == "patched")["pass"] and not next(
            x for x in v if x["variant"] == "negctl_no_causality")["pass"]
        mask[p] = cite("pass" if ok else "FAIL", f, "event=verdict: patched pass, negctl_no_causality fails")

    def verdicts(profile: str, pred) -> str:
        rep = reps[profile]
        runs = {k: v for k, v in rep.items() if f"_{profile}_" in k and pred(rep[k])}
        ok = [k for k, v in runs.items() if v["verdict"] in ("pass", "negative control fails its gates")]
        return cite(f"{len(ok)}/{len(runs)}", srfs[profile], f"runs[{profile}, {pred.__doc__}] verdict pass or control fails")

    def gated(r):
        """gated runs and negative controls"""
        return bool(r.get("gated") or r.get("negative_control"))

    def top1(profile: str) -> str:
        runs = {k: v for k, v in reps[profile].items() if k.startswith(f"decode_{profile}_")}
        ok = [k for k, v in runs.items() if not v["top1_violations"]]
        return cite(f"{len(ok)}/{len(runs)}", srfs[profile], f"runs[decode_{profile}_*] with no top1_violations")

    lines = ["| check on the p150 | fast | accurate | evidence |", "| --- | --- | --- | --- |",
             f"| `test_pcc_device.py -m device` (vision and decoder stages, perturbed-weights control; both profiles in one run) "
             f"| {_junit('device_tests_pcc')} | {_junit('device_tests_pcc', ACC)} | `{P150}/device_tests_pcc.xml`, "
             f"`{ACC}/device_tests_pcc.xml` |",
             f"| `test_e2e_device.py` (shipped samples' first token, gate and held-out answer agreement at N 1) | "
             f"{_junit('device_tests_e2e_fast')} | {_junit('device_tests_e2e_accurate', ACC)} | `{P150}/device_tests_e2e_fast.xml`, "
             f"`{ACC}/device_tests_e2e_accurate.xml` |",
             f"| Gemma3 image-mask check, decoder layer 0 (patch 0001 tracks HF with the mask, unpatched tracks HF without "
             f"it, the no-causality control fails) | {mask['fast']} | {mask['accurate']} | `{P150}/gemma3-image-mask/`, "
             f"`{ACC}/gemma3-image-mask/` |",
             f"| Per-stage reruns inside their frozen gates (negative controls: failing them) | {verdicts('fast', gated)} | "
             f"{verdicts('accurate', gated)} | `{srf}` |",
             f"| KV-cache decode reruns with fp32's top-1 at prefill and every decode step (prompts: text, long text, "
             f"chest X-ray, VQA-RAD image) | {top1('fast')} | {top1('accurate')} | `{srf}` |",
             f"| `test_e2e_device.py` at `MEDGEMMA_E2E_N=100` (the N=100 gates, both tasks, 100 rows per split and task) | "
             f"{_junit('device_tests_e2e_n100_fast', N100)} | {_junit('device_tests_e2e_n100_accurate', ACC + '/e2e_n100')} | "
             f"`{N100}/`, `{ACC}/e2e_n100/` |",
             f"| Traced decode logits bitwise equal to untraced (fp32 bits), teacher-forced on the same tokens (six "
             f"requests in serving order: text, text, VQA-RAD image, chest X-ray, long text, text; 16 steps each; a request "
             f"that captures a trace runs that step eagerly) | {trace_equal(TRACE, 'fast')} | {trace_equal(ACC + '/trace', 'accurate')} "
             f"| `{TRACE}/decode_trace_fast.jsonl`, `{ACC}/trace/decode_trace_accurate.jsonl` |",
             f"| Server smoke, `POST /predict` answered (8 new tokens) | {smokes('fast')} | {smokes('acc', ACC)} | "
             f"`{P150}/image_path/`, `{ACC}/image_path/` |"]
    return "\n".join(lines)


def trace_equal(where: str, profile: str) -> str:
    f = f"{where}/decode_trace_{profile}.jsonl"
    steps = [r for r in map(json.loads, filter(str.strip, (ROOT / f).read_text().splitlines())) if r["event"] == "step"]
    replayed = [r for r in steps if r["replayed"]]
    return cite(f"{sum(r['bitwise_equal'] for r in replayed)}/{len(replayed)} replayed steps "
                f"(+{len(steps) - len(replayed)} capture steps eager)", f, "event=step rows with replayed, bitwise_equal")


def smokes(tag: str, where: str = P150) -> str:
    files = sorted((ROOT / f"{where}/image_path").glob(f"srv_{tag}_*.smoke.json"))
    ok = sum(json.loads(x.read_text()).get("predict_status") == 200 for x in files)
    return cite(f"{ok}/{len(files)}", f"{where}/image_path/srv_{tag}_*.smoke.json", "predict_status 200")


def n100_table(model: str = "") -> str:
    """The N=100 answer-agreement gates (frozen, never loosened) next to this PC's value, as test_e2e_device.py scores
    it (first word of closed VQA-RAD answers, whole text of open ones) on the eval_full copies of the N=100 runs."""
    import importlib.util

    sys.path.insert(0, str(ROOT / "code"))
    spec = importlib.util.spec_from_file_location("e2e", ROOT / "code/tt_medgemma/tests/test_e2e_device.py")
    e2e_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2e_mod)
    sub = f"{model}/" if model else ""
    gf = f"code/tt_medgemma/tests/{sub}test_e2e_device.gates.json"
    gates = json.loads((ROOT / gf).read_text())["gates"]
    fp32f = f"eval/{sub}results_fp32_cpu.json"
    fp32 = json.loads((ROOT / fp32f).read_text())
    label = "MedGemma-1.5-4B, " if model else ""
    rows = [f"| {label}N=100 gate, answer agreement with fp32 CPU | fast: this PC, gate | accurate: this PC, gate |",
            "| --- | --- | --- |"]
    for task, split, name in (("medqa", "gate", "MedQA letter, gate split"), ("medqa", "heldout", "MedQA letter, held-out split"),
                              ("vqa_rad", "gate", "VQA-RAD, gate split"), ("vqa_rad", "heldout", "VQA-RAD, held-out split")):
        cells = []
        for p in ("fast", "accurate"):
            f = f"{proot(p)}/{sub}eval_full/results_tt_{p}_{split}.json"
            v = e2e_mod.task_agreement(json.loads((ROOT / f).read_text()), fp32, split, task)
            g = gates[f"{p}:{split}.{task}_answer_agreement"]
            cells.append(cite(f"{v:.2f}", f, f"test_e2e_device.task_agreement vs {fp32f}") + ", >= "
                         + cite(f"{g['threshold']:g}", gf, f"gates.{p}:{split}.{task}_answer_agreement.threshold"))
        rows.append(f"| {name} | {cells[0]} | {cells[1]} |")
    return "\n".join(rows)


def splice(text: str, header: str, table: str) -> str:
    """Replace the indented markdown table that starts with `header` by `table`."""
    lines, ind = text.split("\n"), "    "
    i = lines.index(ind + header)
    j = i
    while j < len(lines) and lines[j].startswith(ind + "|"):
        j += 1
    return "\n".join(lines[:i] + [ind + x for x in table.split("\n")] + lines[j:])


TRACE = f"{P150}/trace"
N100 = f"{P150}/e2e_n100"


M15 = "medgemma-1.5-4b-it"
M15_FP32 = f"eval/{M15}/results_fp32_cpu.json"


def m15_eval_table() -> str:
    """MedGemma-1.5-4B on the frozen splits: the p150 runs where they exist, N from its committed fp32 CPU reference.
    Its fp32 accuracy column is not shown: that reference is not included in v0.1."""
    rows = ["| eval, MedGemma-1.5-4B | split | fast (p150) | accurate (p150) | N |",
            "| --- | --- | --- | --- | --- |"]
    for split, label in (("gate", "gate"), ("heldout", "held-out")):
        for task, key, n_key, name, fmt in (
                ("vqa_rad", "closed_accuracy", "n_closed", "VQA-RAD test, closed (yes/no) accuracy", ".3f"),
                ("vqa_rad", "open_token_f1", "n_open", "VQA-RAD test, open-question token F1", ".3f"),
                ("medqa", "accuracy", "n", "MedQA 4-option accuracy (letter scoring)", ".2f")):
            cells = []
            for p in ("fast", "accurate"):
                f = f"{proot(p)}/{M15}/eval_full/results_tt_{p}_{split}.json"
                if (ROOT / f).is_file():
                    m = json.loads((ROOT / f).read_text())["splits"][split][task]["metrics"]
                    cells.append(cite(format(m[key], fmt), f, f"splits.{split}.{task}.metrics.{key}"))
                else:
                    cells.append("not run")
            n_ = json.loads((ROOT / M15_FP32).read_text())["splits"][split][task]["metrics"][n_key]
            n = cite(str(n_), M15_FP32, f"splits.{split}.{task}.metrics.{n_key}")
            rows.append(f"| {name} | {label} | {cells[0]} | {cells[1]} | {n} |")
    return "\n".join(rows)


M15_P150 = f"{P150}/{M15}"


def m15_runs_table() -> str:
    """MedGemma-1.5-4B on the p150: its device tests against its own frozen gates, the stage report, traced decode.
    `accurate` reads the 2026-12-17 runs of the adfb639 row (proot)."""
    m15 = {p: f"{proot(p)}/{M15}" for p in ("fast", "accurate")}
    reps = {p: json.loads((ROOT / f"{m15[p]}/stage_report.json").read_text())["runs"] for p in m15}
    srfs = {p: f"{m15[p]}/stage_report.json" for p in m15}
    tests = {p: f"{m15[p]}/tests" for p in m15}
    srf = f"{srfs['fast']}`, `{srfs['accurate']}"

    def count(profile: str, pred, ok, what: str) -> str:
        runs = {k: v for k, v in reps[profile].items() if f"_{profile}_" in k and pred(k, v)}
        good = [k for k, v in runs.items() if ok(v)]
        return cite(f"{len(good)}/{len(runs)}", srfs[profile], f"runs[{profile}, {what}]")

    def gated(profile: str) -> str:
        return count(profile, lambda k, v: v.get("gated") and not v.get("negative_control"),
                     lambda v: v["verdict"] == "pass", "gated real runs, verdict pass")

    def controls(profile: str) -> str:
        return count(profile, lambda k, v: v.get("negative_control") and v.get("gated"),
                     lambda v: v["verdict"] == "negative control fails its gates", "controls with a gated stage that fail it")

    def ungated_controls(profile: str) -> str:
        names = sorted(k for k, v in reps[profile].items()
                       if f"_{profile}_" in k and v.get("negative_control") and not v.get("gated"))
        return cite(f"{len(names)} ({', '.join(f'`{n}`' for n in names)})", srfs[profile],
                    f"runs[{profile}, negative_control and not gated]")

    def top1(profile: str) -> str:
        return count(profile, lambda k, v: k.startswith(f"decode_{profile}_"), lambda v: not v["top1_violations"],
                     "decode_* runs with no top1_violations")

    args = json.loads((ROOT / f"{M15_P150}/model_args_diff.json").read_text())
    differ = cite(str(args["compared"]), f"{M15_P150}/model_args_diff.json", "compared")
    unexpected = cite(str(len(args["unexpected"])), f"{M15_P150}/model_args_diff.json", "len(unexpected)")
    return "\n".join([
        "| check on the p150, MedGemma-1.5-4B | fast | accurate | evidence |", "| --- | --- | --- | --- |",
        f"| gemma3 `ModelArgs` of both checkpoints, attributes compared / differing apart from names and paths | "
        f"{differ} / {unexpected} | (fast only) | `{M15_P150}/model_args_diff.json` |",
        f"| `test_pcc_device.py -m device` (vision and decoder stages against the MedGemma-1.5-4B gates, perturbed-weights "
        f"control; both profiles in one run) | {_junit('device_tests_pcc', tests['fast'])} | "
        f"{_junit('device_tests_pcc', tests['accurate'])} | `{tests['fast']}/`, `{tests['accurate']}/` |",
        f"| `test_e2e_device.py` at `MEDGEMMA_E2E_N=100` (the MedGemma-1.5-4B N=100 gates) | "
        f"{_junit('device_tests_e2e_n100_fast', tests['fast'])} | {_junit('device_tests_e2e_n100_accurate', tests['accurate'])} "
        f"| `{tests['fast']}/`, `{tests['accurate']}/` |",
        f"| Runs gated and inside their frozen gates | {gated('fast')} | "
        f"{gated('accurate')} | `{srf}` |",
        f"| Negative controls with a gated stage, failing it | {controls('fast')} | {controls('accurate')} | `{srf}` |",
        f"| Negative controls with no gated stage (run and reported, no gate to fail) | {ungated_controls('fast')} | "
        f"{ungated_controls('accurate')} | `{srf}` |",
        f"| KV-cache decode runs with fp32's top-1 at prefill and every decode step (prompts: text, long text, chest "
        f"X-ray, VQA-RAD image) | {top1('fast')} | {top1('accurate')} | `{srf}` |",
        f"| Traced decode logits bitwise equal to untraced (fp32 bits), six requests in serving order, 16 steps each | "
        f"{trace_equal(m15['fast'] + '/trace', 'fast')} | {trace_equal(m15['accurate'] + '/trace', 'accurate')} | "
        f"`{m15['fast']}/trace/`, `{m15['accurate']}/trace/` |"])


def speed_cost_table() -> str:
    """The accurate row's speed before (2026-12-11, the old row) and after (2026-12-17, the adfb639 row), p50."""
    st = _speed_module()

    def p50(f: str) -> dict:
        recs = [json.loads(x) for x in (ROOT / f).read_text().splitlines() if x.strip()]
        return {r["row"]: r for r in recs if r["profile"] == "accurate"}

    files = {(m, w): (f"{w}/speed/{m}p150_accurate.jsonl") for m in ("", f"{M15}/") for w in (P150, ACC)}
    recs = {k: p50(f) for k, f in files.items()}
    lines = ["| accurate profile, p50 before (old row, 2026-12-11) -> after (adfb639 row, 2026-12-17) | MedGemma-4B | "
             "MedGemma-1.5-4B |", "|---|---|---|"]
    for key, row in st.ROWS.items():
        cells = []
        for m in ("", f"{M15}/"):
            a, b = recs[(m, P150)].get(key), recs[(m, ACC)].get(key)
            if not (a and b):
                cells.append("not run")
                continue
            x, y = a["ms"]["p50"], b["ms"]["p50"]
            cells.append(cite(f"{x:.1f}", files[(m, P150)], f"row={key} p50 ({a['time']})") + " -> "
                         + cite(f"{y:.1f}", files[(m, ACC)], f"row={key} p50 ({b['time']})") + f" ms ({100 * (y / x - 1):+.1f}%)")
        lines.append(f"| {row.label} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def m15_tables() -> list[str]:
    if not (ROOT / M15_FP32).is_file():
        return []
    tables = [m15_eval_table(), n100_table(M15)]
    if (ROOT / f"{M15_P150}/stage_report.json").is_file() and (ROOT / f"{M15_P150}/tests/device_tests_pcc.xml").is_file():
        tables.append(m15_runs_table())
    for p in ("fast", "accurate"):
        f = f"{proot(p)}/speed/{M15}/p150_{p}.jsonl"
        if (ROOT / f).is_file():
            tables.append(p150_speed_table(p, f, "MedGemma-1.5-4B, "))
    return tables


def p150_tables() -> list[str]:
    if not (ROOT / f"{P150}/speed/p150_fast.jsonl").is_file():
        return []
    return [p150_runs_table(), p150_eval_table(), n100_table(), p150_speed_table("fast"), p150_speed_table("accurate"),
            speed_cost_table()] + m15_tables()


def write_card(acc: str, stages: str, neg: str, lim: dict, extra: list[str] = ()) -> None:
    path = ROOT / "tt-model.yaml"
    text = splice(path.read_text(), acc.split("\n")[0], acc)
    text = splice(text, stages.split("\n")[0], stages)
    for table in extra:
        text = splice(text, table.split("\n")[0], table)
    lines = text.split("\n")
    k = next(i for i, x in enumerate(lines) if x.startswith("    Negative controls:"))
    lines[k] = "    Negative controls: " + neg + "."
    text = "\n".join(lines)
    for key, value in lim.items():
        text = text.replace("{" + key + "}", value)
    path.write_text(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    acc, stages, neg, lim = accuracy_table(), stage_table(), negative_controls(), limitation_numbers()
    p150 = p150_tables()
    if a.write:
        write_card(acc, stages, neg, lim, p150)
    if a.check:
        import yaml

        card = yaml.safe_load((ROOT / "tt-model.yaml").read_text())["card"]
        tables = [("accuracy table", acc), ("stage table", stages)] + [(t.split("\n")[0], t) for t in p150]
        missing = [name for name, text in tables if text not in card["performance"]]
        text = "\n".join(str(v) for v in card.values())
        missing += [f"cited number {t}" for t, _, _ in sources if t not in text]
        print("card numbers match their sources" if not missing else f"card out of date: {missing}")
        return 1 if missing else 0
    print(acc, "", stages, "", "Negative controls: " + neg + ".", "", json.dumps(lim), sep="\n")
    lines = ["# Card sources", "", "Every number in `card.performance` and `card.limitations` of `tt-model.yaml`, with the "
             "committed file and key it was copied from. Generated by `packaging/card_numbers.py`; "
             "`packaging/card_numbers.py --check` fails when the card and these files disagree.", "",
             "| number | file | key |", "| --- | --- | --- |"]
    lines += [f"| {t} | `{f}` | `{k}` |" for t, f, k in sources]
    (ROOT / "packaging/CARD_SOURCES.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
