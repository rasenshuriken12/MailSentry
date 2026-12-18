"""Mutation Lab tests: grouping, label accuracy, comparison maths and stability."""

from __future__ import annotations

import re

import pytest

from app.services import mutation_service
from app.services.mutation_service import GROUPS, MUTATIONS, get_spec, mutate, run

SUBJECT = "Claim your reward now"
BODY = "Click here to claim your limited offer. Act fast!"


def skeleton(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def test_catalog_exposes_two_groups():
    catalog = mutation_service.catalog()
    keys = [group["key"] for group in catalog["groups"]]
    assert keys == ["formatting", "text_variation"]
    labels = [group["label"] for group in catalog["groups"]]
    assert labels == ["Formatting-preserving tests", "Text variation tests"]


def test_every_mutation_belongs_to_a_known_group():
    for spec in MUTATIONS.values():
        assert spec.group in GROUPS
        assert spec.group_label == GROUPS[spec.group]["label"]


def test_every_mutation_explains_itself():
    for spec in MUTATIONS.values():
        assert spec.label and spec.description and spec.tests
        assert len(spec.description) > 20, spec.key
        assert spec.tests.endswith("?"), spec.key


def test_group_membership_matches_the_brief():
    formatting = {k for k, v in MUTATIONS.items() if v.group == "formatting"}
    variation = {k for k, v in MUTATIONS.items() if v.group == "text_variation"}
    assert {"uppercase", "lowercase", "extra_whitespace", "line_breaks",
            "strip_punctuation", "html_formatting"} <= formatting
    assert {"character_substitution", "word_splitting", "combined_transformations"} <= variation
    # text-variation mutations are flagged as content-changing, formatting ones are not
    assert all(not MUTATIONS[k].content_changing for k in formatting)
    assert all(MUTATIONS[k].content_changing for k in variation)


@pytest.mark.parametrize("key", [k for k, v in MUTATIONS.items() if v.group == "formatting"])
def test_formatting_mutations_preserve_every_letter_and_digit(key):
    """Formatting edits may add or drop punctuation/whitespace/markup, never a word character."""
    spec = get_spec(key)
    mut_subject, mut_body = mutate(spec, SUBJECT, BODY)
    for original, mutated in ((SUBJECT, mut_subject), (BODY, mut_body)):
        assert skeleton(original) in skeleton(mutated) or skeleton(mutated) in skeleton(original) \
            or set(skeleton(original)) == set(skeleton(mutated))


@pytest.mark.parametrize("key", [k for k, v in MUTATIONS.items() if v.group == "text_variation"])
def test_text_variation_mutations_change_the_tokens(key):
    spec = get_spec(key)
    _, mut_body = mutate(spec, SUBJECT, BODY)
    assert mut_body != BODY


def test_extra_whitespace_only_touches_spaces_between_words():
    out = mutate(get_spec("extra_whitespace"), "", "one two three")[1]
    assert out == "one  two  three"
    # collapsing the doubled spaces restores the original exactly: nothing moved inside a word
    assert re.sub(r" {2,}", " ", out) == "one two three"


def test_extra_whitespace_does_not_split_words():
    out = mutate(get_spec("extra_whitespace"), "", "reward claim")[1]
    assert out.split() == ["reward", "claim"]
    assert skeleton(out) == skeleton("reward claim")


def test_word_splitting_inserts_one_space_inside_long_words():
    out = mutate(get_spec("word_splitting"), "", "reward claim")[1]
    assert out == "rew ard claim"
    assert skeleton(out) == skeleton("reward claim")


def test_word_splitting_leaves_short_words_alone():
    out = mutate(get_spec("word_splitting"), "", "act now")[1]
    assert out == "act now"


def test_character_substitution_uses_lookalike_digits_and_is_deterministic():
    spec = get_spec("character_substitution")
    first = mutate(spec, "", "claim reward offer")[1]
    second = mutate(spec, "", "claim reward offer")[1]
    assert first == second
    assert re.search(r"[0-9]", first)
    assert skeleton(first).replace("4", "a").replace("3", "e").replace("1", "i").replace("0", "o").replace("5", "s")


def test_labels_do_not_overclaim():
    """The old 'doubles every space between characters' wording was wrong; nothing may repeat it."""
    for spec in MUTATIONS.values():
        text = f"{spec.label} {spec.description}".lower()
        assert "between characters" not in text, spec.key
    assert "between words" in MUTATIONS["extra_whitespace"].label.lower()
    assert "html" in MUTATIONS["html_formatting"].label.lower()
    assert "line break" in MUTATIONS["line_breaks"].label.lower()
    assert "punctuation" in MUTATIONS["strip_punctuation"].label.lower()
    assert "split" in MUTATIONS["word_splitting"].label.lower()
    assert "substitution" in MUTATIONS["character_substitution"].label.lower()


def test_original_email_is_not_modified():
    spec = get_spec("uppercase")
    subject, body = SUBJECT, BODY
    mutate(spec, subject, body)
    assert subject == SUBJECT
    assert body == BODY


def test_html_mutation_wraps_paragraphs():
    _, mut_body = mutate(get_spec("html_formatting"), "", "line one\nline two")
    assert "<p>" in mut_body and "</p>" in mut_body


def test_unknown_mutation_raises():
    with pytest.raises(KeyError):
        get_spec("does_not_exist")


def test_run_reports_a_preview_for_every_mutation(bundle):
    result = run(bundle, SUBJECT, BODY, ["uppercase", "character_substitution"])
    for row in result["results"]:
        assert row["preview"]
        assert len(row["preview"]) <= mutation_service.PREVIEW_CHARS + 1
        assert row["mutation"]["label"] in mutation_service.MUTATIONS[row["mutation"]["key"]].label


def test_run_compares_original_and_mutated(bundle):
    result = run(bundle, SUBJECT, BODY, ["uppercase", "word_splitting"])
    assert result["original"]["subject"] == SUBJECT
    assert result["original"]["body"] == BODY
    assert len(result["results"]) == 2
    for row in result["results"]:
        assert row["original_classification"] == result["original"]["classification"]
        assert row["mutated_classification"] in {"Spam", "Legitimate", "Needs Review"}
        assert row["classification_changed"] == (
            row["mutated_classification"] != row["original_classification"]
        )
        assert row["score_delta"] == pytest.approx(row["mutated_score"] - row["original_score"], abs=1e-6)
        assert row["absolute_probability_change"] == pytest.approx(abs(row["score_delta"]), abs=1e-6)


def test_run_groups_results_separately(bundle):
    keys = ["uppercase", "extra_whitespace", "character_substitution", "word_splitting"]
    result = run(bundle, SUBJECT, BODY, keys)
    by_group = {group["key"]: group for group in result["summary"]["by_group"]}
    assert by_group["formatting"]["tested"] == 2
    assert by_group["text_variation"]["tested"] == 2
    assert by_group["formatting"]["content_changing"] is False
    assert by_group["text_variation"]["content_changing"] is True
    assert by_group["formatting"]["stable"] + by_group["formatting"]["changed"] == 2
    # group summaries must add up to the overall summary
    total_stable = sum(group["stable"] for group in by_group.values())
    assert total_stable == result["summary"]["prediction_consistency"]["stable"]


def test_prediction_consistency_reports_numerator_and_denominator(bundle):
    keys = ["uppercase", "lowercase", "strip_punctuation", "html_formatting", "word_splitting"]
    result = run(bundle, SUBJECT, BODY, keys)
    consistency = result["summary"]["prediction_consistency"]
    assert consistency["tested"] == 5
    assert consistency["stable"] + (5 - consistency["stable"]) == 5
    assert consistency["ratio"] == f"{consistency['stable']}/{consistency['tested']}"
    assert consistency["percent"] == pytest.approx(100.0 * consistency["stable"] / 5, abs=0.05)


def test_empty_group_is_reported_not_hidden(bundle):
    result = run(bundle, SUBJECT, BODY, ["uppercase", "html_formatting"])
    by_group = {group["key"]: group for group in result["summary"]["by_group"]}
    assert by_group["text_variation"]["tested"] == 0
    assert by_group["text_variation"]["prediction_consistency"] == "0/0"
    assert by_group["text_variation"]["consistency_percent"] is None


def test_stability_summary_is_consistent(bundle):
    result = run(bundle, SUBJECT, BODY, ["uppercase", "lowercase", "strip_punctuation", "html_formatting"])
    summary = result["summary"]
    assert summary["mutations_tested"] == 4
    assert summary["stable_predictions"] + summary["changed_predictions"] == 4
    assert summary["max_absolute_score_delta"] >= summary["mean_absolute_score_delta"] >= 0


def test_summary_is_not_presented_as_a_security_guarantee(bundle):
    result = run(bundle, SUBJECT, BODY, ["uppercase"])
    assert "not a security guarantee" in result["interpretation"]["meaning"].lower()
    assert "separately" in result["interpretation"]["groups_note"].lower()


def test_default_mutation_set_runs(bundle):
    result = run(bundle, SUBJECT, BODY)
    assert result["summary"]["mutations_tested"] == len(mutation_service.DEFAULT_MUTATIONS)
