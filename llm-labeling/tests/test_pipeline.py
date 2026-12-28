import csv
import json

from conftest import write_csv
from labeler.cli import main
from labeler.config import load_config
from labeler.constraints import violations
from labeler.io_utils import read_csv, read_jsonl


def cli(project, *args):
    return main(["-c", str(project / "config.yaml"), "--mock", *args])


def rewrite(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def test_end_to_end(project):
    runs = project / "runs_mock"
    assert cli(project, "validate") == 0

    # gold split + dev run + eval
    assert cli(project, "split-gold") == 0
    dev, test = read_csv(project / "data/gold/dev.csv"), read_csv(project / "data/gold/test.csv")
    assert len(dev) + len(test) == 60 and not {r["id"] for r in dev} & {r["id"] for r in test}
    assert cli(project, "run", "--run-id", "dev", "--input", str(project / "data/gold/dev.csv")) == 0
    assert cli(project, "eval", "--run-id", "dev", "--gold", str(project / "data/gold/dev.csv")) == 0
    report = json.loads((runs / "dev" / "eval_dev.json").read_text())
    assert report["joint"]["models"]["A"]["exact_match"] > 0.5  # oracle mock with ~12% noise per axis

    # main run -> merge -> review
    assert cli(project, "run", "--run-id", "m") == 0
    assert cli(project, "merge", "--run-id", "m") == 0
    merged = read_jsonl(runs / "m" / "merged.jsonl")
    assert len(merged) == 300  # 60 gold-in-raw + 240 raw
    review = [x for x in merged if x["status"] == "review"]
    assert review and any(x["status"] == "auto" for x in merged)

    assert cli(project, "review-export", "--run-id", "m") == 0
    q = next((runs / "m" / "review").glob("review_queue_*.csv"))
    text = q.read_text(encoding="utf-8")
    assert "mock-a" not in text and "mock-b" not in text  # model identity hidden
    rows = read_csv(q)
    assert len(rows) == len(review)
    assert cli(project, "export", "--run-id", "m", "--strict") == 2  # still pending

    # 1) an impossible combination is rejected, 2) a valid option is accepted via `pick`,
    # 3) an invalid `pick` (option itself breaks the rules) is rejected, 4) rows are filled manually otherwise
    cfg = load_config(project / "config.yaml", mock=True)
    def valid(opt):
        parts = opt.split("|") if opt else []
        return len(parts) == 3 and not violations(cfg, dict(zip(cfg.tasks, parts)))
    rows[0]["final_c_label"], rows[0]["final_s_label"], rows[0]["final_a_label"] = "C0", "S_LEX", "A0"
    n_invalid_pick = 0
    for r in rows[1:]:
        if valid(r["option_1"]):
            r["pick"] = "1"
        else:
            r["final_c_label"], r["final_s_label"], r["final_a_label"] = "C2", "S0", "A_GEN"
    rows[1]["pick"] = "2" if not valid(rows[1]["option_2"]) and rows[1]["option_2"] else rows[1]["pick"]
    rewrite(q, rows)
    assert cli(project, "review-import", "--run-id", "m", "--file", str(q), "--annotator", "t") == 1  # row 1 rejected
    assert len(read_jsonl(runs / "m" / "human.jsonl")) >= len(rows) - 2
    rows[0]["final_s_label"] = "S0"
    for r in rows:  # clear any picks that were rejected so the second import is clean
        if r["pick"] and not valid(r[f"option_{r['pick']}"]):
            r["pick"], r["final_c_label"], r["final_s_label"], r["final_a_label"] = "", "C2", "S0", "A_GEN"
    rewrite(q, rows)
    assert cli(project, "review-import", "--run-id", "m", "--file", str(q), "--annotator", "t") == 0

    assert cli(project, "review-export", "--run-id", "m") == 0  # nothing left
    assert cli(project, "export", "--run-id", "m", "--strict") == 2  # QC not done yet

    # blind QC
    assert cli(project, "qc-sample", "--run-id", "m") == 0
    blind = runs / "m" / "qc" / "qc_blind.csv"
    assert "auto" not in blind.read_text(encoding="utf-8").lower().replace("auto-", "")
    key = {str(k["id"]): k["labels"] for k in read_jsonl(runs / "m" / "qc" / "qc_key.jsonl")}
    qrows = read_csv(blind)
    for r in qrows:  # annotator who agrees with every auto label -> PASS
        for t in ("c_label", "s_label", "a_label"):
            r[f"human_{t}"] = key[r["id"]][t]
    rewrite(blind, qrows)
    assert cli(project, "qc-score", "--run-id", "m", "--file", str(blind)) == 0
    assert json.loads((runs / "m" / "qc" / "qc_report.json").read_text())["verdict"] == "PASS"
    assert cli(project, "export", "--run-id", "m", "--strict") == 0
    final = read_csv(runs / "m" / "final.csv")
    assert len(final) == 300 and all(r["c_label"] and r["s_label"] and r["a_label"] for r in final)
    assert {r["source"] for r in final} == {"auto_agree", "human"}
    # annotator who disagrees on everything -> FAIL
    for r in qrows:
        vals = ("C2", "S0", "A_GEN") if key[r["id"]]["c_label"] != "C2" else ("C0", "S0", "A0")
        r["human_c_label"], r["human_s_label"], r["human_a_label"] = vals
    rewrite(blind, qrows)
    assert cli(project, "qc-score", "--run-id", "m", "--file", str(blind)) == 0
    assert json.loads((runs / "m" / "qc" / "qc_report.json").read_text())["verdict"] == "FAIL"
    assert cli(project, "export", "--run-id", "m", "--strict") == 2


def test_qc_rejects_incomplete_invalid_and_stale_samples(project):
    assert cli(project, "run", "--run-id", "qc", "--limit", "40") == 0
    assert cli(project, "merge", "--run-id", "qc") == 0
    assert cli(project, "qc-sample", "--run-id", "qc") == 0
    base = project / "runs_mock" / "qc"
    blind, key_path = base / "qc/qc_blind.csv", base / "qc/qc_key.jsonl"
    labels = {str(k["id"]): k["labels"] for k in read_jsonl(key_path)}
    rows = read_csv(blind)
    for r in rows:
        for task, value in labels[r["id"]].items():
            r[f"human_{task}"] = value
    rewrite(blind, rows)
    assert cli(project, "qc-score", "--run-id", "qc", "--file", str(blind)) == 0
    report = base / "qc/qc_report.json"

    invalid = [r.copy() for r in rows]
    invalid[0]["human_c_label"] = ""
    rewrite(blind, invalid)
    assert cli(project, "qc-score", "--run-id", "qc", "--file", str(blind)) == 2
    assert json.loads(report.read_text())["verdict"] == "INCOMPLETE"
    invalid[0]["human_c_label"] = "unknown"
    rewrite(blind, invalid)
    assert cli(project, "qc-score", "--run-id", "qc", "--file", str(blind)) == 2
    invalid[0].update(human_c_label="C0", human_s_label="S_LEX", human_a_label="A0")
    rewrite(blind, invalid)
    assert cli(project, "qc-score", "--run-id", "qc", "--file", str(blind)) == 2
    rewrite(blind, rows[:-1])
    assert cli(project, "qc-score", "--run-id", "qc", "--file", str(blind)) == 2
    rewrite(blind, rows + [rows[0]])
    assert cli(project, "qc-score", "--run-id", "qc", "--file", str(blind)) == 2
    invalid = [r.copy() for r in rows]
    invalid[0]["id"] = "unexpected"
    rewrite(blind, invalid)
    assert cli(project, "qc-score", "--run-id", "qc", "--file", str(blind)) == 2
    rewrite(blind, rows)
    with (base / "merged.jsonl").open("a", encoding="utf-8") as f:
        f.write("\n")
    assert cli(project, "qc-score", "--run-id", "qc", "--file", str(blind)) == 2


def test_gold_leaking_into_prompt_is_excluded_from_eval(project, capsys):
    guide = project / "guideline" / "guideline_public.md"
    guide.write_text(guide.read_text(encoding="utf-8") + '\n* `"gold text number 7 xyz"` → `C0 | S0 | A0`\n', encoding="utf-8")
    assert cli(project, "run", "--run-id", "g", "--input", str(project / "data/gold/gold.csv")) == 0
    assert cli(project, "eval", "--run-id", "g", "--gold", str(project / "data/gold/gold.csv")) == 0
    out = capsys.readouterr().out
    assert "1 gold rows excluded" in out and "59 gold rows evaluated" in out


def test_resume_and_prompt_guard(project):
    assert cli(project, "run", "--run-id", "r", "--limit", "40") == 0
    assert len(read_jsonl(project / "runs_mock" / "r" / "raw_A.jsonl")) == 40
    assert cli(project, "run", "--run-id", "r", "--limit", "40") == 0
    assert len(read_jsonl(project / "runs_mock" / "r" / "raw_A.jsonl")) == 40  # nothing redone
    assert cli(project, "run", "--run-id", "r", "--limit", "60") == 0
    assert len(read_jsonl(project / "runs_mock" / "r" / "raw_A.jsonl")) == 60  # only the 20 new ones
    sp = project / "prompts" / "v1" / "system.txt"
    sp.write_text(sp.read_text(encoding="utf-8") + "\n- quy tắc mới\n", encoding="utf-8")
    assert cli(project, "run", "--run-id", "r", "--limit", "60") == 2  # blocked: prompt changed
    assert cli(project, "run", "--run-id", "r", "--limit", "60", "--force") == 0


def test_truncated_last_line_is_tolerated(project):
    assert cli(project, "run", "--run-id", "t", "--limit", "10") == 0
    with (project / "runs_mock" / "t" / "raw_A.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"id": "99", "parsed": ')  # simulate a crash mid-write
    assert cli(project, "run", "--run-id", "t", "--limit", "10") == 0


def test_bad_input_and_bad_gold_fail_loudly(project, capsys):
    bad = project / "bad.csv"
    write_csv(bad, ["id", "text"], [(1, "hello"), (1, "again")])
    assert cli(project, "run", "--run-id", "b", "--input", str(bad)) == 2
    assert "duplicate id" in capsys.readouterr().err
    g = read_csv(project / "data/gold/gold.csv")
    g[0]["s_label"] = "S_FIG"; g[0]["c_label"] = "C0"; g[0]["a_label"] = "A0"  # breaks C0 => S0
    rewrite(project / "data/gold/gold.csv", g)
    assert cli(project, "split-gold") == 2
    assert "Fix the gold file first" in capsys.readouterr().err
