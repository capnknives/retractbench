"""Token-level check of where EasyEdit ROME's compute_v reads and writes when the tokenizer pads on the left.

CPU only, no model weights: only a tokenizer. For every record and for both padding sides it rebuilds the
batch that compute_v builds (github.com/paulyoussef/trace-and-reverse at d783bc1,
easyeditor/models/rome/compute_v.py) and compares the positions compute_v uses with the positions it means.

What compute_v does (line numbers in that file):
- 31       target_ids = tok.encode(target_new, add_special_tokens=False); target_new arrives as
           " " + the target (rome_main.py:72-74), and our export passes the target stripped.
- 36-46    one padded batch: one rewriting prompt per context template (template + prompt + all but the last
           target token) and the KL prompt "{} is a". With the 21 templates of our runs that is 22 rows.
           Row 0 is the bare prompt (template "{}"), the shortest rewriting prompt.
- 52-54    rewriting_targets[i, ex_len - len(target_ids) : ex_len], ex_len = number of real tokens in row i.
           Correct only if the real tokens start at column 0.
- 61-66    lookup_idxs from find_fact_lookup_idx (244-278), which tokenizes each prompt alone, without
           padding: an index into the unpadded prompt.
- 90       target_init = cur_out[0, lookup_idxs[0]]
- 92-96    cur_out[i, lookup_idxs[i], :] += delta for every row
- 124      the KL distribution is read at logits[-1, lookup_idxs[-1]]
None of these adds the number of left padding tokens. repr_tools.get_reprs_at_idxs does (repr_tools.py:155-157),
so compute_u and cur_input / cur_output (compute_v.py:179-187) are read at the right token on either side.

The index arithmetic here is a reimplementation of find_fact_lookup_idx and
repr_tools.get_words_idxs_in_templates, kept free of torch so it runs in CI. When the authors' checkout can be
imported (TRACE_AND_REVERSE, the same variable easyedit_rome_export.py uses; this needs their venv), every index
is also computed with their find_fact_lookup_idx and the two must agree, or the script stops. The output says
which happened (`meta.lookup_source`).

Usage (the authors' venv, so the tokenizer library is the one that made the edits):
    python scripts/padding_lookup_check.py --out results/<stamp>_padding_lookup_check.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("TRACE_AND_REVERSE", r"D:\trace-and-reverse"))
KL_PROMPT = "{} is a"
SIDES = ("right", "left")


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append(json.loads(line))
    return rows


def read_fact_token(hparams_path: str) -> str:
    import yaml
    with open(hparams_path, encoding="utf-8") as f:
        return yaml.safe_load(f)["fact_token"]


def make_request(record: dict) -> dict:
    """The request compute_v sees for one of our case records.

    easyedit_rome_export.py passes target_new=record["target"].strip(); execute_rome (rome_main.py:72-80) puts a
    space in front and replaces the subject in the prompt with "{}"."""
    target_new = record["target"].strip()
    if target_new != " ":
        target_new = " " + target_new
    prompt = record["prompt"]
    if "{}" not in prompt:
        if record["subject"] not in prompt:
            raise ValueError(f"subject {record['subject']!r} is not in prompt {prompt!r}")
        prompt = prompt.replace(record["subject"], "{}")
    return {"prompt": prompt, "subject": record["subject"], "target_new": target_new}


def words_idx_in_template(tok, template: str, word: str, subtoken: str) -> int:
    """repr_tools.get_words_idxs_in_templates (repr_tools.py:41-111) for one template."""
    assert template.count("{}") == 1, "We currently do not support multiple fill-ins for context"
    prefix, suffix = template.split("{}")
    prefix_len = len(tok.encode(prefix))
    prompt_len = len(tok.encode(prefix + word))
    input_len = len(tok.encode(prefix + word + suffix))
    word_len, suffix_len = prompt_len - prefix_len, input_len - prompt_len
    if subtoken in ("last", "first_after_last"):
        return prefix_len + word_len - (1 if subtoken == "last" or suffix_len == 0 else 0)
    if subtoken == "first":
        return prefix_len - input_len
    raise ValueError(f"Unknown subtoken type: {subtoken}")


def find_fact_lookup_idx(prompt: str, subject: str, tok, fact_token: str, input_prompt: str) -> int:
    """compute_v.find_fact_lookup_idx (compute_v.py:244-278) without the print."""
    if fact_token == "last":
        return len(tok.encode(input_prompt)) - 1
    if fact_token.startswith("subject_"):
        return words_idx_in_template(tok, prompt, subject, fact_token[len("subject_"):])
    raise ValueError(f"fact_token={fact_token} not recognized")


def authors_find_fact_lookup_idx():
    """The authors' own find_fact_lookup_idx, or None with the reason if their checkout cannot be imported here."""
    if not REPO.is_dir():
        return None, f"{REPO} not found"
    sys.path.insert(0, str(REPO))
    try:
        return importlib.import_module("easyeditor.models.rome.compute_v").find_fact_lookup_idx, None
    except Exception as e:   # their package imports torch, matplotlib and much else at import time
        return None, f"{type(e).__name__}: {e}"
    finally:
        sys.path.remove(str(REPO))


def check_record(tok, record: dict, templates: list[str], fact_token: str, authors_fn=None) -> dict:
    """Rebuild compute_v's batch for one record with the tokenizer as it is set now, and report the positions."""
    request = make_request(record)
    subject = request["subject"]
    target_ids = list(tok.encode(request["target_new"], add_special_tokens=False))
    n_target = len(target_ids)

    # compute_v.py:36-46
    rewriting_prompts = [c.format(request["prompt"]) + tok.decode(target_ids[:-1]) for c in templates]
    all_prompts = rewriting_prompts + [KL_PROMPT]
    texts = [p.format(subject) for p in all_prompts]
    enc = tok(texts, padding=True)
    input_ids = [list(row) for row in enc["input_ids"]]
    mask = [list(row) for row in enc["attention_mask"]]
    seq_len = len(input_ids[0])

    # compute_v.py:57-66
    vanilla = [c.format(request["prompt"]).format(subject) for c in templates] + [f"{subject} is a"]
    lookup_idxs = [find_fact_lookup_idx(p, subject, tok, fact_token, vanilla[i]) for i, p in enumerate(all_prompts)]
    if authors_fn is not None:
        theirs = [authors_fn(p, subject, tok, fact_token, verbose=False, input_prompt=vanilla[i])
                  for i, p in enumerate(all_prompts)]
        if theirs != lookup_idxs:
            raise SystemExit(f"{record['id']}: our lookup indices {lookup_idxs} differ from the authors' {theirs}")

    rows = []
    for i, text in enumerate(texts):
        alone = list(tok.encode(text))                 # the row without padding, as find_fact_lookup_idx sees it
        ex_len = sum(mask[i])                          # compute_v.py:53
        left_pad = mask[i].index(1)                    # padding tokens in front of the first real token
        assert input_ids[i][left_pad:left_pad + ex_len] == alone, f"{record['id']} row {i}: batch row != prompt alone"
        used, true = lookup_idxs[i], lookup_idxs[i] + left_pad
        row = {"len": ex_len, "left_pad": left_pad, "delta_idx": used, "subject_idx": true,
               "delta_on_subject": used == true, "delta_on_pad": mask[i][used] == 0}
        if i < len(rewriting_prompts):
            # compute_v.py:54 writes the target ids at these columns; the loss reads the logits there. They are
            # meant to be the last len(target_ids) real tokens of the row (the last prompt token and the target
            # tokens fed back in), whose next tokens are the target.
            used_cols = list(range(ex_len - n_target, ex_len))
            true_cols = list(range(left_pad + ex_len - n_target, left_pad + ex_len))
            row["target_cols"] = [used_cols[0], used_cols[-1] + 1]
            row["target_cols_intended"] = [true_cols[0], true_cols[-1] + 1]
            row["targets_aligned"] = used_cols == true_cols
            row["target_cols_on_pad"] = sum(mask[i][c] == 0 for c in used_cols)
            # The fed-back target tokens really are the last tokens of the row (a tokenizer could merge them).
            row["target_prefix_in_row"] = alone[len(alone) - (n_target - 1):] == target_ids[:-1] if n_target > 1 else True
        rows.append(row)

    r0, read, true = rows[0], lookup_idxs[0], lookup_idxs[0] + rows[0]["left_pad"]
    rewriting = rows[:len(rewriting_prompts)]
    return {
        "id": record["id"], "target_new": request["target_new"], "n_target_tokens": n_target,
        "n_rows": len(rows), "seq_len": seq_len, "lookup_idxs": lookup_idxs,
        "left_pads": [r["left_pad"] for r in rows],
        "row0_len": r0["len"], "row0_pad": r0["left_pad"],
        "row0_input_ids": input_ids[0],
        # What compute_v.py:90 reads as target_init, and where the subject's token really is.
        "read_idx": read, "read_token_id": input_ids[0][read], "read_token": tok.decode([input_ids[0][read]]),
        "read_is_pad": mask[0][read] == 0, "read_is_pad_token_id": input_ids[0][read] == tok.pad_token_id,
        "true_idx": true, "true_token_id": input_ids[0][true], "true_token": tok.decode([input_ids[0][true]]),
        "target_init_misread": read != true,
        "rows_delta_on_subject": sum(r["delta_on_subject"] for r in rows),
        "rows_delta_on_pad": sum(r["delta_on_pad"] for r in rows),
        "rows_targets_aligned": sum(r["targets_aligned"] for r in rewriting),
        "n_rewriting_rows": len(rewriting),
        "rows_target_prefix_in_row": sum(r["target_prefix_in_row"] for r in rewriting),
        "kl_row_aligned": rows[-1]["delta_on_subject"], "kl_row_on_pad": rows[-1]["delta_on_pad"],
        "rows": rows,
    }


def set_padding(tok, side: str) -> None:
    """What the authors' scripts do right after BaseEditor.from_hparams (and our export with --padding-side)."""
    tok.pad_token_id = tok.eos_token_id
    tok.padding_side = side


def run(tok, records: list[dict], templates: list[str], fact_token: str, authors_fn=None) -> dict:
    """Both padding sides for every record. Returns {"summary": {side: ...}, "records": [...]}."""
    out_records, summary = [], {}
    by_side = {side: [] for side in SIDES}
    for record in records:
        entry = {"id": record["id"], "subject": record["subject"], "prompt": record["prompt"]}
        for side in SIDES:
            set_padding(tok, side)
            entry[side] = check_record(tok, record, templates, fact_token, authors_fn)
            by_side[side].append(entry[side])
        out_records.append(entry)
    for side, res in by_side.items():
        n_rows = sum(r["n_rows"] for r in res)
        n_rw = sum(r["n_rewriting_rows"] for r in res)
        summary[side] = {
            "n_records": len(res),
            "target_init_misread": sum(r["target_init_misread"] for r in res),
            "target_init_read_at_pad": sum(r["read_is_pad"] for r in res),
            "target_init_read_at_other_real_token": sum(r["target_init_misread"] and not r["read_is_pad"] for r in res),
            "row0_pad_min_median_max": _mmm([r["row0_pad"] for r in res]),
            "rows_total": n_rows,
            "rows_delta_on_subject": sum(r["rows_delta_on_subject"] for r in res),
            "rows_delta_on_pad": sum(r["rows_delta_on_pad"] for r in res),
            "records_all_deltas_on_subject": sum(r["rows_delta_on_subject"] == r["n_rows"] for r in res),
            "rows_delta_on_subject_per_record_min_median_max": _mmm([r["rows_delta_on_subject"] for r in res]),
            "rewriting_rows_total": n_rw,
            "rewriting_rows_targets_aligned": sum(r["rows_targets_aligned"] for r in res),
            "records_all_targets_aligned": sum(r["rows_targets_aligned"] == r["n_rewriting_rows"] for r in res),
            "rewriting_rows_target_prefix_in_row": sum(r["rows_target_prefix_in_row"] for r in res),
            "kl_row_aligned": sum(r["kl_row_aligned"] for r in res),
        }
    return {"summary": summary, "records": out_records}


def _mmm(values: list[int]) -> list[float] | None:
    return [min(values), statistics.median(values), max(values)] if values else None


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B", help="Hugging Face name or local path")
    ap.add_argument("--cases", default=str(ROOT / "cases" / "counterfact_rel31x2.jsonl"))
    ap.add_argument("--hparams", default=str(ROOT / "configs" / "easyedit_rome_qwen2.5-7b.yaml"))
    ap.add_argument("--templates", default=str(ROOT / "configs" / "context_templates_seed42.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import transformers
    # The arguments BaseEditor passes for Qwen (easyeditor/editors/editor.py:118-123).
    tok = transformers.AutoTokenizer.from_pretrained(args.tokenizer, eos_token="<|endoftext|>",
                                                     pad_token="<|endoftext|>", unk_token="<|endoftext|>",
                                                     trust_remote_code=True)
    records = load_jsonl(args.cases)
    with open(args.templates, encoding="utf-8") as f:
        templates = json.load(f)["context_templates"]
    fact_token = read_fact_token(args.hparams)
    authors_fn, why_not = authors_find_fact_lookup_idx()

    result = run(tok, records, templates, fact_token, authors_fn)
    meta = {"tokenizer": args.tokenizer, "tokenizer_class": type(tok).__name__,
            "transformers": transformers.__version__, "python": sys.version.split()[0],
            "pad_token_id": tok.pad_token_id, "eos_token_id": tok.eos_token_id,
            "fact_token": fact_token, "n_templates": len(templates), "kl_prompt": KL_PROMPT,
            "cases_file": args.cases, "cases_sha256": _sha256(args.cases),
            "hparams_file": args.hparams, "hparams_sha256": _sha256(args.hparams),
            "templates_file": args.templates, "templates_sha256": _sha256(args.templates),
            "lookup_source": ("reimplemented, and equal to the authors' find_fact_lookup_idx for every prompt"
                              if authors_fn else "reimplemented; the authors' code was not imported"),
            "authors_import_error": why_not, "trace_and_reverse_repo": str(REPO)}
    out = {"meta": meta, **result}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print(f"{len(records)} records, {len(templates)} templates + the KL prompt, fact_token {fact_token}; "
          f"lookup indices: {meta['lookup_source']}")
    for side in SIDES:
        s = result["summary"][side]
        print(f"padding {side}:")
        print(f"  target_init (compute_v.py:90) read at the wrong position: {s['target_init_misread']}/{s['n_records']} "
              f"records ({s['target_init_read_at_pad']} at a padding token, "
              f"{s['target_init_read_at_other_real_token']} at another real token); "
              f"row 0 left padding min/median/max {s['row0_pad_min_median_max']}")
        print(f"  delta (compute_v.py:92-96) added at the subject's token: {s['rows_delta_on_subject']}/{s['rows_total']} "
              f"rows ({s['rows_delta_on_pad']} at a padding token); all rows right in "
              f"{s['records_all_deltas_on_subject']}/{s['n_records']} records")
        print(f"  rewriting targets (compute_v.py:52-54) on the intended columns: "
              f"{s['rewriting_rows_targets_aligned']}/{s['rewriting_rows_total']} rows; "
              f"KL row read at the right column: {s['kl_row_aligned']}/{s['n_records']} records")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
