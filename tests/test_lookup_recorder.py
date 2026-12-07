"""lookup_recorder: the wrappers put everything back, and the recorded norms are the MLP output's."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("lookup_recorder", ROOT / "scripts" / "lookup_recorder.py")
lr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lr)


class Handle:
    def __init__(self, store):
        self.store = store
        store.append(self)

    def remove(self):
        self.store.remove(self)


class FakeModule:
    def __init__(self):
        self.hooks = []

    def register_forward_pre_hook(self, fn, with_kwargs=False):
        return Handle(self.hooks)

    def register_forward_hook(self, fn):
        return Handle(self.hooks)


class FakeModel(FakeModule):
    def __init__(self):
        super().__init__()
        self.mlp = FakeModule()

    def named_modules(self):
        return [("", self), ("mlp", self.mlp)]


def fakes(fail=False):
    model = FakeModel()
    cv = SimpleNamespace(find_fact_lookup_idx=lambda *a, **k: 3)
    during = {}

    def compute_v(*a, **k):
        during["find_patched"] = cv.find_fact_lookup_idx is not orig_find
        during["hooks"] = (len(model.hooks), len(model.mlp.hooks))
        during["idx"] = cv.find_fact_lookup_idx("p", "s")
        if fail:
            raise RuntimeError("boom")
        return "v"

    orig_find = cv.find_fact_lookup_idx
    rome_main = SimpleNamespace(compute_v=compute_v)
    return model, cv, rome_main, compute_v, orig_find, during


def test_everything_is_restored():
    model, cv, rome_main, compute_v, orig_find, during = fakes()
    with lr.record_lookup(rome_main, cv, model, tok=None, mlp_module_name="mlp"):
        assert rome_main.compute_v is not compute_v
        assert rome_main.compute_v() == "v"                    # the result is passed through
        assert cv.find_fact_lookup_idx is orig_find            # back as soon as compute_v returns
        assert model.hooks == [] and model.mlp.hooks == []
    assert during == {"find_patched": True, "hooks": (1, 1), "idx": 3}
    assert rome_main.compute_v is compute_v
    assert cv.find_fact_lookup_idx is orig_find


def test_everything_is_restored_when_compute_v_raises():
    model, cv, rome_main, compute_v, orig_find, _ = fakes(fail=True)
    with pytest.raises(RuntimeError, match="boom"):
        with lr.record_lookup(rome_main, cv, model, tok=None, mlp_module_name="mlp"):
            rome_main.compute_v()
    assert rome_main.compute_v is compute_v
    assert cv.find_fact_lookup_idx is orig_find
    assert model.hooks == [] and model.mlp.hooks == []


def test_recorded_norms_on_a_tiny_model():
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.emb = torch.nn.Embedding(10, 4)
            self.mlp = torch.nn.Linear(4, 4)

        def forward(self, input_ids, attention_mask=None):
            return self.mlp(self.emb(input_ids))

    model = Tiny()
    tok = SimpleNamespace(padding_side="left", pad_token_id=0)
    # Two rows padded on the left: row 0 has 3 padding tokens, row 1 none. Subject index 1 in both prompts.
    ids = torch.tensor([[0, 0, 0, 5, 6], [1, 2, 3, 4, 7]])
    mask = torch.tensor([[0, 0, 0, 1, 1], [1, 1, 1, 1, 1]])
    cv = SimpleNamespace(find_fact_lookup_idx=lambda *a, **k: 1)
    outs = []

    def compute_v():
        for _ in range(2):
            cv.find_fact_lookup_idx()
        outs.append(model(input_ids=ids, attention_mask=mask))
        outs.append(model(input_ids=ids[:1], attention_mask=mask[:1]))   # a later pass, not recorded
        return "v"

    rome_main = SimpleNamespace(compute_v=compute_v)
    plain = model(input_ids=ids, attention_mask=mask)
    with lr.record_lookup(rome_main, cv, model, tok, "mlp") as rec:
        assert rome_main.compute_v() == "v"
        rome_main.compute_v()                                            # a second call leaves the record alone
    assert rome_main.compute_v is compute_v
    assert len(model._forward_pre_hooks) == 0 and len(model.mlp._forward_hooks) == 0
    assert torch.equal(outs[0], plain)                                   # the forward pass is unchanged

    assert rec["lookup_idxs"] == [1, 1] and rec["left_pads"] == [3, 0]
    assert rec["input_ids_row0"] == [0, 0, 0, 5, 6]
    assert (rec["read_idx"], rec["true_idx"]) == (1, 4)
    assert (rec["read_token_id"], rec["true_token_id"]) == (0, 6)
    assert rec["read_is_pad"] is True and rec["padding_side"] == "left"
    assert rec["read_norm"] == pytest.approx(plain[0, 1].double().norm().item())
    assert rec["true_norm"] == pytest.approx(plain[0, 4].double().norm().item())
    assert rec["norms_at_subject_idx"][1] == pytest.approx(rec["norms_at_lookup_idx"][1])


def test_summarize_counts_and_token_check():
    rec = {"padding_side": "left", "pad_token_id": 0, "input_ids_row0": [0, 0, 5, 6], "lookup_idxs": [1, 3],
           "left_pads": [2, 0], "left_pad_row0": 2, "read_idx": 1, "read_token_id": 0, "read_is_pad": True,
           "read_norm": 180.0, "true_idx": 3, "true_token_id": 6, "true_norm": 18.0}
    export = {"meta": {"padding_side": "left"},
              "cases": {"a": {"rewrite_acc_post": 1.0, "update_fro": 16.0, "lookup": rec},
                        "b": {"rewrite_acc_post": 1.0, "update_fro": 4.0}}}
    check = {"records": [{"id": "a", "left": {"row0_input_ids": [0, 0, 5, 6], "lookup_idxs": [1, 3]},
                          "right": {"row0_input_ids": [5, 6, 0, 0], "lookup_idxs": [1, 3]}}]}
    s = lr.summarize(export, check)["summary"]
    assert (s["n_cases"], s["n_with_lookup"]) == (2, 1)
    assert s["read_at_wrong_index"] == s["read_at_pad"] == s["read_token_is_pad_token"] == 1
    assert s["read_norm_min_median_max"] == [180.0, 180.0, 180.0]
    assert s["token_check_row0_equal"] == s["token_check_lookup_idxs_equal"] == 1
