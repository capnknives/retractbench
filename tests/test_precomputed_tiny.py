"""Precomputed (replayed) rank-one edits on the tiny random Llama. Mechanics only."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from retractbench import run_case  # noqa: E402
from retractbench.editors.precomputed import PrecomputedRomeEditor, load_easyedit_updates  # noqa: E402
from retractbench.editors.rome import drop_top_singular  # noqa: E402
from test_grace_tiny import CASE  # noqa: E402
from test_rome_tiny import editor, make_tiny  # noqa: E402


@pytest.fixture()
def tiny_with_update():
    """A real trained update from RomeEditor on the tiny model, to replay."""
    model, tok = make_tiny()
    ed = editor(model, tok, revoke_mode="restore")
    try:
        h = ed.apply(CASE)
        dW = h["dW"].clone()
    finally:
        ed.close()
    return model, tok, dW


def test_replay_matches_original_edit_and_restore_is_exact(tiny_with_update):
    model, tok, dW = tiny_with_update
    ed = PrecomputedRomeEditor(model, tok, {CASE.id: dW}, layer=1, revoke_mode="restore")
    try:
        W0 = ed.W.detach().clone()
        r = run_case(ed, CASE, max_new_tokens=3)
        assert r.edit_success, r.outputs[CASE.prompt]
        assert r.revocation_exact
        assert torch.equal(ed.W, W0)
        assert ed.revoke_log[-1]["edit_fro"] == pytest.approx(dW.norm().item(), rel=1e-5)
    finally:
        ed.close()


def test_subtract_and_svd_modes(tiny_with_update):
    model, tok, dW = tiny_with_update
    for mode, name in (("subtract", "easyedit-rome-subtract"), ("svd", "easyedit-rome-svd1")):
        ed = PrecomputedRomeEditor(model, tok, {CASE.id: dW}, layer=1, revoke_mode=mode, svd_q=1)
        try:
            assert ed.name == name
            W0 = ed.W.detach().clone()
            h = ed.apply(CASE)
            ed.revoke(h)
            if mode == "svd":
                expected = drop_top_singular(W0 + dW, 1)
                assert torch.allclose(ed.W, expected, atol=1e-5)
            else:
                assert ed.revoke_log[-1]["residual_fro"] < 1e-5 * dW.norm().item()
        finally:
            ed.close()


def test_null_edit_control(tiny_with_update):
    """Zero updates (run_rome.py --null-edit): the edit changes nothing, restore is
    exact, and svd leaves exactly the base matrix minus its top-q components."""
    model, tok, dW = tiny_with_update
    zeros = {CASE.id: torch.zeros_like(dW)}
    for mode in ("restore", "svd"):
        ed = PrecomputedRomeEditor(model, tok, zeros, layer=1, revoke_mode=mode, svd_q=1, source="null-edit")
        try:
            W0 = ed.W.detach().clone()
            r = run_case(ed, CASE, max_new_tokens=3)
            assert all(o["after_write"] == o["base"] for o in r.outputs.values())
            if mode == "restore":
                assert torch.equal(ed.W, W0)
                assert r.revocation_exact
            else:
                assert ed.name == "null-edit-svd1"
                assert torch.allclose(ed.W, drop_top_singular(W0, 1), atol=1e-5)
        finally:
            ed.close()


def test_rejects_inverse_wrong_shape_and_unknown_case(tiny_with_update):
    model, tok, dW = tiny_with_update
    with pytest.raises(ValueError):
        PrecomputedRomeEditor(model, tok, {CASE.id: dW}, layer=1, revoke_mode="inverse")
    with pytest.raises(ValueError):
        PrecomputedRomeEditor(model, tok, {CASE.id: dW.T}, layer=1)
    ed = PrecomputedRomeEditor(model, tok, {"other": dW}, layer=1)
    try:
        with pytest.raises(KeyError):
            ed.apply(CASE)
    finally:
        ed.close()


def test_load_easyedit_updates_rebuilds_outer_product(tmp_path):
    u, v = torch.randn(5), torch.randn(3)
    blob = {"meta": {"weight_shape": [3, 5]},
            "cases": {"a": {"left": u, "right": v, "transpose": True, "rewrite_acc_post": 1.0},
                      "b": {"left": v, "right": u, "transpose": False, "rewrite_acc_post": 0.5}}}
    p = tmp_path / "x.pt"
    torch.save(blob, p)
    updates, meta, info = load_easyedit_updates(str(p))
    assert torch.allclose(updates["a"], torch.outer(u, v).T)
    assert torch.allclose(updates["b"], torch.outer(v, u))
    assert updates["a"].shape == (3, 5) and updates["b"].shape == (3, 5)
    assert info["b"]["rewrite_acc_post"] == 0.5 and "left" not in info["a"]


def test_layer_from_weight_name():
    from retractbench.editors.precomputed import layer_from_weight_name
    assert layer_from_weight_name("model.layers.5.mlp.down_proj.weight") == 5
    assert layer_from_weight_name("base_model.model.model.layers.27.mlp.down_proj.weight") == 27
    assert layer_from_weight_name("layers.3.mlp.down_proj.weight") == 3
    with pytest.raises(ValueError):
        layer_from_weight_name("transformer.h.5.mlp.c_proj.weight")


def test_weight_dtype_is_passed_through():
    from retractbench.editors.rome import _F32Linear
    model, tok = make_tiny(torch.bfloat16)
    dW = torch.zeros(32, 64)
    ed = PrecomputedRomeEditor(model, tok, {CASE.id: dW}, layer=1, weight_dtype="native")
    try:
        assert not isinstance(ed.mlp.down_proj, _F32Linear)
        assert ed.W.dtype == torch.bfloat16
        assert ed.config()["weight_dtype"] == "native" and ed.name.endswith("-native")
    finally:
        ed.close()
    ed = PrecomputedRomeEditor(model, tok, {CASE.id: dW}, layer=1)
    try:
        assert isinstance(ed.mlp.down_proj, _F32Linear) and ed.W.dtype == torch.float32
    finally:
        ed.close()
