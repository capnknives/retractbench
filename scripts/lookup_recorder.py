"""Record what EasyEdit ROME's compute_v reads in its first forward pass, without changing the edit.

Used by easyedit_rome_export.py --record-lookup. compute_v (easyeditor/models/rome/compute_v.py in
trace-and-reverse at d783bc1) takes target_init from the MLP output of row 0 at lookup_idxs[0] (line 90), an
index found in the unpadded prompt (find_fact_lookup_idx, lines 244-278). With left padding the subject's last
token is at lookup_idxs[0] + the number of padding tokens in front of row 0. This records, for one edit, the
norm of the MLP output at both positions and the token ids there.

How: `record_lookup` replaces rome_main.compute_v with a wrapper for the length of one edit. While the real
compute_v runs, the wrapper collects the return values of find_fact_lookup_idx (the function is called as
before and its result passed through), and holds two hooks: a forward pre-hook on the model that copies the
input_ids and attention_mask of the first forward call, and a forward hook on the edit layer's MLP that reads
its output in that first call. The hooks return None, so PyTorch passes the tensors on untouched; the MLP hook
is registered before nethook's, and in the first pass delta is zero anyway. Everything is put back when
compute_v returns or raises, and rome_main.compute_v when the `with` block ends.

No torch import at module level: the hooks only call tensor methods, so the restore logic is tested without torch.

The export keeps the records in its .pt file. To get them out as JSON (our venv or theirs):
    python scripts/lookup_recorder.py EXPORT.pt OUT.json [TOKEN_CHECK.json]
TOKEN_CHECK.json is the output of padding_lookup_check.py; with it, row 0 and the lookup indices recorded during
the edits are compared with what the tokenizer-only check built.
"""
from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def record_lookup(rome_main, compute_v_module, model, tok, mlp_module_name: str):
    """Yields a dict that is filled during the first compute_v call made inside the block.

    rome_main: the module whose global `compute_v` execute_rome calls. compute_v_module: the module compute_v
    is defined in, where it looks up find_fact_lookup_idx. mlp_module_name: hparams.mlp_module_tmp.format(layer).
    """
    record: dict = {}
    orig_compute_v = rome_main.compute_v

    def recording_compute_v(*args, **kwargs):
        if record:                                   # only the first call of the block is recorded
            return orig_compute_v(*args, **kwargs)
        orig_find = compute_v_module.find_fact_lookup_idx
        lookup_idxs: list[int] = []
        seen: dict = {}

        def recording_find(*a, **k):
            idx = orig_find(*a, **k)
            lookup_idxs.append(int(idx))
            return idx

        def model_pre_hook(module, a, k):
            if "input_ids" not in seen:
                ids = k["input_ids"] if "input_ids" in k else a[0]
                seen["input_ids"] = ids.detach().cpu()
                mask = k.get("attention_mask")
                seen["attention_mask"] = mask.detach().cpu() if mask is not None else None

        def mlp_hook(module, a, output):
            if "done" in seen or "input_ids" not in seen:
                return None
            seen["done"] = True
            record.update(_measure(seen["input_ids"], seen["attention_mask"], lookup_idxs, output, tok))
            return None

        compute_v_module.find_fact_lookup_idx = recording_find
        handles = []
        try:
            handles.append(model.register_forward_pre_hook(model_pre_hook, with_kwargs=True))
            handles.append(dict(model.named_modules())[mlp_module_name].register_forward_hook(mlp_hook))
            return orig_compute_v(*args, **kwargs)
        finally:
            for h in handles:
                h.remove()
            compute_v_module.find_fact_lookup_idx = orig_find

    rome_main.compute_v = recording_compute_v
    try:
        yield record
    finally:
        rome_main.compute_v = orig_compute_v


def _measure(input_ids, attention_mask, lookup_idxs: list[int], mlp_out, tok) -> dict:
    """The record for one edit. input_ids / attention_mask: the padded batch; mlp_out: (batch, seq, hidden)."""
    n_rows, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if attention_mask is None or len(lookup_idxs) != n_rows or tuple(mlp_out.shape[:2]) != (n_rows, seq_len):
        return {"error": f"unexpected shapes: input_ids {tuple(input_ids.shape)}, mlp output "
                         f"{tuple(mlp_out.shape)}, {len(lookup_idxs)} lookup indices"}
    mask = attention_mask.tolist()
    left_pads = [row.index(1) for row in mask]        # padding tokens in front of the first real token
    out = mlp_out.detach().double()
    read, true = lookup_idxs[0], lookup_idxs[0] + left_pads[0]
    row0 = input_ids[0].tolist()
    return {
        "padding_side": tok.padding_side, "pad_token_id": tok.pad_token_id,
        "input_ids_row0": row0, "attention_mask_row0": mask[0],
        "lookup_idxs": list(lookup_idxs), "left_pads": left_pads, "left_pad_row0": left_pads[0],
        # compute_v.py:90 reads read_idx; the subject's last token is at true_idx.
        "read_idx": read, "read_token_id": row0[read], "read_is_pad": mask[0][read] == 0,
        "read_norm": out[0, read].norm().item(),
        "true_idx": true, "true_token_id": row0[true], "true_norm": out[0, true].norm().item(),
        # The same two norms for every row: where delta is added (compute_v.py:92-96) and where the subject is.
        "norms_at_lookup_idx": [out[i, idx].norm().item() for i, idx in enumerate(lookup_idxs)],
        "norms_at_subject_idx": [out[i, idx + left_pads[i]].norm().item() for i, idx in enumerate(lookup_idxs)],
    }


def summarize(export: dict, token_check: dict | None = None) -> dict:
    """The 'lookup' records of an export as plain JSON, with counts. No tensors in, none out.

    token_check: the output of padding_lookup_check.py; if given, row 0 and the lookup indices recorded on the
    GPU are compared with what the tokenizer-only check built for the same padding side."""
    cases = {cid: c["lookup"] for cid, c in export["cases"].items() if "lookup" in c}
    per_case = []
    for cid, rec in cases.items():
        c = export["cases"][cid]
        per_case.append({"id": cid, "rewrite_acc_post": c["rewrite_acc_post"], "update_fro": c["update_fro"], **rec})
    n = len(per_case)
    summary = {
        "n_cases": len(export["cases"]), "n_with_lookup": n,
        "padding_side": export["meta"].get("padding_side"),
        "read_at_wrong_index": sum(r["read_idx"] != r["true_idx"] for r in per_case),
        "read_at_pad": sum(r["read_is_pad"] for r in per_case),
        "read_token_is_pad_token": sum(r["read_token_id"] == r["pad_token_id"] for r in per_case),
        "read_norm_min_median_max": _mmm([r["read_norm"] for r in per_case]),
        "true_norm_min_median_max": _mmm([r["true_norm"] for r in per_case]),
        "left_pad_row0_min_median_max": _mmm([r["left_pad_row0"] for r in per_case]),
    }
    if token_check is not None:
        side = summary["padding_side"]
        built = {r["id"]: r[side] for r in token_check["records"]}
        summary["token_check_cases_compared"] = sum(r["id"] in built for r in per_case)
        summary["token_check_row0_equal"] = sum(
            r["id"] in built and built[r["id"]]["row0_input_ids"] == r["input_ids_row0"] for r in per_case)
        summary["token_check_lookup_idxs_equal"] = sum(
            r["id"] in built and built[r["id"]]["lookup_idxs"] == r["lookup_idxs"] for r in per_case)
    meta = {k: export["meta"].get(k) for k in ("cases_file", "cases_sha256", "hparams_sha256", "padding_side",
                                               "torch", "transformers", "gpu", "retractbench_commit",
                                               "trace_and_reverse_commit", "modal_task_id", "record_lookup")}
    return {"meta": meta, "summary": summary, "per_case": per_case}


def _mmm(values: list) -> list | None:
    import statistics
    return [min(values), statistics.median(values), max(values)] if values else None


def main():
    """python scripts/lookup_recorder.py EXPORT.pt OUT.json [TOKEN_CHECK.json]"""
    import json
    import sys

    import torch
    if len(sys.argv) not in (3, 4):
        raise SystemExit(main.__doc__)
    export = torch.load(sys.argv[1], map_location="cpu")
    token_check = None
    if len(sys.argv) == 4:
        with open(sys.argv[3], encoding="utf-8") as f:
            token_check = json.load(f)
    out = summarize(export, token_check)
    out["meta"]["export_file"] = sys.argv[1]
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for k, v in out["summary"].items():
        print(f"{k}: {v}")
    print(f"saved {sys.argv[2]}")


if __name__ == "__main__":
    main()
