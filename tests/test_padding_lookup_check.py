"""padding_lookup_check: compute_v's positions are right with right padding and wrong with left padding.

Runs on an in-memory byte-level BPE tokenizer (no download). It behaves like Qwen's in the two ways that matter
here: no BOS token, and a leading space is part of the token, so decode(target_ids[:-1]) keeps its space.
"""
import ast
import importlib.util
import json
from pathlib import Path

import pytest

tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("padding_lookup_check", ROOT / "scripts" / "padding_lookup_check.py")
plc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plc)

TEMPLATES = json.loads((ROOT / "configs" / "context_templates_seed42.json").read_text(encoding="utf-8"))["context_templates"]
RECORDS = [
    {"id": "a", "subject": "Danielle Darrieux", "prompt": "The mother tongue of Danielle Darrieux is", "target": " English"},
    {"id": "b", "subject": "Thomas Joannes Stieltjes", "prompt": "Thomas Joannes Stieltjes was born in",
     "target": " New York City"},
    {"id": "c", "subject": "Galata", "prompt": "Galata is in", "target": " Istanbul"},
]


@pytest.fixture(scope="module")
def tok():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    corpus = TEMPLATES + [r[k] for r in RECORDS for k in ("prompt", "target", "subject")] + [plc.KL_PROMPT]
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    t.train_from_iterator(corpus, trainer)
    return transformers.PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|endoftext|>",
                                                pad_token="<|endoftext|>", unk_token="<|endoftext|>")


@pytest.fixture(scope="module")
def result(tok):
    return plc.run(tok, RECORDS, TEMPLATES, "subject_last")


def test_templates_file_is_the_log_line():
    line = (ROOT / "results" / "logs" / "modal_rel31_7b_leftpad.log").read_text(encoding="utf-8").split("\n")[48]
    prefix = "Cached context templates "
    assert line.startswith(prefix)
    assert ast.literal_eval(line[len(prefix):]) == TEMPLATES
    assert TEMPLATES[0] == "{}" and len(TEMPLATES) == 21


def test_request_is_what_compute_v_sees():
    req = plc.make_request(RECORDS[0])
    assert req == {"prompt": "The mother tongue of {} is", "subject": "Danielle Darrieux", "target_new": " English"}


def test_right_padding_has_no_misread(result):
    s = result["summary"]["right"]
    assert s["n_records"] == 3
    assert s["target_init_misread"] == 0 and s["target_init_read_at_pad"] == 0
    assert s["rows_delta_on_subject"] == s["rows_total"] == 3 * 22
    assert s["rows_delta_on_pad"] == 0
    assert s["rewriting_rows_targets_aligned"] == s["rewriting_rows_total"] == 3 * 21
    assert s["kl_row_aligned"] == 3
    for rec in result["records"]:
        r = rec["right"]
        assert r["row0_pad"] == 0 and r["read_idx"] == r["true_idx"]
        assert rec["subject"].endswith(r["read_token"].strip())


def test_left_padding_is_flagged(result):
    s = result["summary"]["left"]
    assert s["target_init_misread"] == 3
    assert s["target_init_read_at_pad"] + s["target_init_read_at_other_real_token"] == 3
    assert s["records_all_deltas_on_subject"] == 0 and s["records_all_targets_aligned"] == 0
    assert 0 < s["rows_delta_on_subject"] < s["rows_total"]
    assert 0 < s["rewriting_rows_targets_aligned"] < s["rewriting_rows_total"]
    for rec in result["records"]:
        left, right = rec["left"], rec["right"]
        # Row 0 is the bare prompt, the shortest rewriting prompt, so it is padded.
        assert left["row0_pad"] > 0 and left["target_init_misread"]
        assert left["true_idx"] == left["read_idx"] + left["row0_pad"]
        # The index itself does not depend on the padding side; only the row moves under it.
        assert left["lookup_idxs"] == right["lookup_idxs"]
        assert left["true_token_id"] == right["read_token_id"]
        assert rec["subject"].endswith(left["true_token"].strip())
        # Only rows as long as the longest row of the batch have nothing in front of them.
        assert left["rows_delta_on_subject"] == sum(p == 0 for p in left["left_pads"]) >= 1
        if left["read_is_pad"]:
            assert left["read_is_pad_token_id"]


def test_left_padding_read_position_is_padding_when_the_pad_is_longer_than_the_index(tok):
    plc.set_padding(tok, "left")
    r = plc.check_record(tok, RECORDS[2], TEMPLATES, "subject_last")   # short prompt, subject first
    assert r["row0_pad"] > r["read_idx"]
    assert r["read_is_pad"] and r["read_is_pad_token_id"] and r["read_token"] == "<|endoftext|>"


def test_multi_token_target_columns(tok):
    plc.set_padding(tok, "left")
    r = plc.check_record(tok, RECORDS[1], TEMPLATES, "subject_last")
    assert r["n_target_tokens"] > 1
    assert r["rows_target_prefix_in_row"] == r["n_rewriting_rows"]
    row0 = r["rows"][0]
    width = r["n_target_tokens"]
    assert row0["target_cols"] == [row0["len"] - width, row0["len"]]
    assert row0["target_cols_intended"] == [r["seq_len"] - width, r["seq_len"]]


def test_fact_token_last(tok):
    plc.set_padding(tok, "right")
    r = plc.check_record(tok, RECORDS[0], TEMPLATES, "last")
    assert r["read_idx"] == len(tok.encode(RECORDS[0]["prompt"])) - 1
