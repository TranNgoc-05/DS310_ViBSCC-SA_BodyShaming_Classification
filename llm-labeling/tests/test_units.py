import pytest

from labeler.config import ConfigError, load_config
from labeler.constraints import violations
from labeler.merge import route_row
from labeler.metrics import cohen_kappa, wilson
from labeler.prompt import build_system_prompt
from labeler.sampling import check_gold
from labeler.schema import parse_output

OK = '{"c_label": {"label": "C1"}, "s_label": {"label": "S_FIG"}, "a_label": {"label": "A_BODY"}}'


def cfg_of(project):
    return load_config(project / "config.yaml", mock=True)


def rec(c="C1", s="S_FIG", a="A_BODY", conf=0.9):
    return {"parsed": {t: {"label": l, "confidence": conf, "reason": ""}
                       for t, l in (("c_label", c), ("s_label", s), ("a_label", a))}}


def test_parse_ok_fenced_and_clamped(project):
    cfg = cfg_of(project)
    parsed, err = parse_output("```json\n" + OK.replace('"C1"', '"c1", "confidence": 1.7') + "\n```", cfg)
    assert err is None and parsed["c_label"]["label"] == "C1" and parsed["c_label"]["confidence"] == 1.0


@pytest.mark.parametrize("raw", ["nope", "[]", '{"c_label": {"label": "C1"}}',
                                 OK.replace("S_FIG", "S_NOPE"), OK.replace('"C1"', '"unsure"')])
def test_parse_rejects(project, raw):
    parsed, err = parse_output(raw, cfg_of(project))
    assert parsed is None and err


@pytest.mark.parametrize("c,s,a,ok", [
    ("C0", "S0", "A0", True), ("C1", "S_LEX", "A_GEN", True), ("C2", "S0", "A_HEAD", True),
    ("C0", "S_LEX", "A0", False), ("C0", "S0", "A_BODY", False), ("C1", "S0", "A_BODY", False),
    ("C1", "S_FIG", "A0", False), ("C2", "S_FIG", "A_BODY", False), ("C2", "S0", "A0", False),
])
def test_constraints(project, c, s, a, ok):
    assert (not violations(cfg_of(project), {"c_label": c, "s_label": s, "a_label": a})) is ok


def test_routing_rules(project):
    cfg = cfg_of(project)
    r = lambda a, b: route_row("1", a, b, cfg)  # noqa: E731
    assert r(rec(), rec())["status"] == "auto"
    assert r(rec(), rec())["labels"] == {"c_label": "C1", "s_label": "S_FIG", "a_label": "A_BODY"}
    m = r(rec(), rec(a="A_HEAD"))
    assert m["status"] == "review" and m["why"] == "disagree:a_label"
    assert r(rec(conf=0.2), rec())["why"] == "low_conf:c_label;low_conf:s_label;low_conf:a_label"
    # both models agree but the combination is impossible (C0 with S_LEX) -> human, not auto
    bad = rec("C0", "S_LEX", "A0")
    assert r(bad, bad)["status"] == "review" and "inconsistent:A" in r(bad, bad)["why"]
    assert r(None, rec())["why"] == "parse_error"
    assert r({"parsed": None}, rec())["status"] == "review"


def test_check_gold_flags_problems(project):
    cfg = cfg_of(project)
    rows = [
        {"id": "1", "text": "ok", "c_label": "C0", "s_label": "S0", "a_label": "A0"},
        {"id": "1", "text": "dup", "c_label": "C0", "s_label": "S0", "a_label": "A0"},
        {"id": "2", "text": "bad label", "c_label": "C9", "s_label": "S0", "a_label": "A0"},
        {"id": "3", "text": "broken rule", "c_label": "C0", "s_label": "S_FIG", "a_label": "A0"},
    ]
    good, problems = check_gold(cfg, rows)
    assert len(good) == 1 and len(problems) == 3


def test_metrics():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(cohen_kappa(list("aabb"), list("abab"))) < 1e-9
    lo, hi = wilson(95, 100)
    assert 0.88 < lo < 0.95 < hi < 0.99


def test_prompt_contains_guideline_and_labels(project):
    cfg = cfg_of(project)
    assert cfg.guideline_path == project / "guideline" / "guideline_public.md"
    p = build_system_prompt(cfg)
    assert "Zero-Context" in p and "Danh sách ưu tiên S_LEX" in p  # guideline is embedded verbatim
    assert "<<" not in p
    for lab in ["C0", "C1", "C2", "S0", "S_LEX", "S_FIG", "S_OTH", "A0", "A_BODY", "A_HEAD", "A_GEN"]:
        assert lab in p


def test_local_guideline_takes_precedence(project):
    local_path = project / "guideline" / "guideline_v1.md"
    local_path.write_text("Local guideline for this run.", encoding="utf-8")
    cfg = cfg_of(project)
    assert cfg.guideline_path == local_path
    assert "Local guideline for this run." in build_system_prompt(cfg)


def test_bad_constraint_definition_rejected(project):
    (project / "config.yaml").write_text(
        (project / "config.yaml").read_text(encoding="utf-8").replace("[S0], a_label: [A0]", "[S9], a_label: [A0]"),
        encoding="utf-8")
    with pytest.raises(ConfigError, match="bad `require`"):
        load_config(project / "config.yaml")
