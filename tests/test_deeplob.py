"""DeepLOB as in the paper, with the auxiliary input (D8, D19; ADR 0002 A15, B7; ADR 0006 A1)."""

import numpy as np
import pytest
import torch
import window_factory as wf

from hft.config import LabelsConfig
from hft.datasets.splits import Split
from hft.datasets.windows import WindowDataset
from hft.models.base import DataSpec, SpecMismatch
from hft.models.deeplob import DeepLOB, DeepLOBForecaster, load_deeplob, save_deeplob
from hft.seed import set_seed

LABELS = LabelsConfig(horizon_s=600, threshold_bps=20)


def spec(**kw):
    base = dict(depth=10, window_steps=20, row_step=1, history_rows=20, price="raw", volume="raw")
    return DataSpec(**(base | {"aux": ()} | kw))


def test_the_parameter_count_is_the_layer_list_of_adr_0002_a15():
    conv = (1 * 16 * 2 + 16) + (16 * 16 * 2 + 16)  # 1x2, 1x2
    conv += (16 * 16 * 10 + 16) + 6 * (16 * 16 * 4 + 16)  # 1x10 and six 4x1
    inception = 3 * (16 * 32 + 32) + (32 * 32 * 3 + 32) + (32 * 32 * 5 + 32)
    lstm, head = 4 * (64 * (96 + 64) + 2 * 64), 64 * 3 + 3
    n = sum(p.numel() for p in DeepLOB().parameters())
    assert n == conv + inception + lstm + head == 60_947


@pytest.mark.parametrize("k", [1, 6])
def test_aux_columns_add_only_lstm_weights(k):
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert count(DeepLOB(aux=k)) - count(DeepLOB()) == 4 * 64 * k


@pytest.mark.parametrize("window", [7, 100, 1500])
def test_every_stage_keeps_the_time_length(window):
    net, lengths = DeepLOB(), []
    for block in net.stack.blocks:
        block.register_forward_hook(lambda m, i, o: lengths.append(o.shape[2]))
    x = torch.randn(2, window, 40)
    assert net.stack(x).shape == (2, window, 96)
    assert lengths == [window] * 3
    assert net(x, torch.empty(2, window, 0)).shape == (2, 3)


def test_an_input_row_reaches_only_the_receptive_field():
    # six 4x1 kernels padded (1, 2) reach 6 rows back and 12 ahead, the 5x1 branch 2 each way
    net, j = DeepLOB().double(), 50
    x = torch.randn(1, 100, 40, dtype=torch.double)
    changed = x.clone()
    changed[0, j] += 1
    moved = (net.stack(x) != net.stack(changed))[0].any(dim=1).nonzero().ravel()
    assert moved.min() == j - 14 and moved.max() == j + 8


def test_the_answer_is_read_at_the_last_row():
    torch.manual_seed(0)
    net, x = DeepLOB().double(), torch.randn(4, 60, 40, dtype=torch.double, requires_grad=True)
    net(x)[:, 2].sum().backward()
    reach = x.grad.abs().sum(dim=(0, 2))
    assert reach[-5:].sum() > 100 * reach[:5].sum()


def test_aux_row_j_enters_the_lstm_at_step_j_only():
    net, seen = DeepLOB(aux=2), []
    net.lstm.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach()))
    level, aux = torch.randn(1, 30, 40), torch.randn(1, 30, 2)
    net(level, aux)
    changed = aux.clone()
    changed[0, 11] += 1
    net(level, changed)
    assert (seen[0] != seen[1])[0].any(dim=1).nonzero().ravel().tolist() == [11]
    assert torch.equal(seen[0][0, :, 96:], aux[0])


def test_the_same_seed_gives_the_same_weights():
    def weights(seed):
        set_seed(seed)
        return torch.cat([p.ravel() for p in DeepLOB().parameters()])

    assert torch.equal(weights(1), weights(1)) and not torch.equal(weights(1), weights(2))


def test_the_compiled_stack_serves_full_batches_only():
    # another batch size would recompile the graph at every chunk's last batch
    net, calls = DeepLOB(), []
    stack = net.stack
    net.use_compiled(lambda x: calls.append(len(x)) or stack(x), batch_size=4)
    for n in (4, 3, 4):
        net(torch.randn(n, 8, 40), torch.empty(n, 8, 0))
    assert calls == [4, 4]
    assert not any("compiled" in k for k in net.state_dict())


def test_a_saved_model_round_trips_with_its_spec_and_labels(tmp_path):
    net, s = DeepLOB(), spec()
    save_deeplob(tmp_path / "m.pt", net, s, LABELS)
    back, got, labels = load_deeplob(tmp_path / "m.pt")
    assert got == s and labels == LABELS
    x = torch.randn(3, 20, 40)
    assert torch.equal(net(x, torch.empty(3, 20, 0)), back(x, torch.empty(3, 20, 0)))


@pytest.fixture
def val(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path)
    cfg = wf.config(tmp_path, window=20)
    return WindowDataset(cfg, Split.VAL, feature_dir=fdir, label_dir=ldir)


def test_the_forecaster_returns_one_row_of_logits_per_point_in_order(val):
    net = DeepLOB().eval()
    f = DeepLOBForecaster(net, DataSpec.of(val), torch.device("cpu"), batch_size=16)
    d, r = val.eval_points(stride=3)
    out = f.predict(val, d, r)
    batch = val.read(d, r)
    with torch.no_grad():
        want = net(torch.from_numpy(batch.level), torch.from_numpy(batch.aux)).numpy()
    np.testing.assert_allclose(out.logits, want, atol=1e-5)
    np.testing.assert_allclose(np.exp(out.log_proba).sum(axis=1), 1)
    assert np.array_equal(out.pred, want.argmax(axis=1))


@pytest.mark.parametrize("change", [{"row_step": 3}, {"history_rows": 99}, {"price": "bps"}])
def test_a_model_refuses_data_of_another_spec(val, change):
    s = DataSpec(**(DataSpec.of(val).__dict__ | change))
    f = DeepLOBForecaster(DeepLOB(), s, torch.device("cpu"), batch_size=4)
    with pytest.raises(SpecMismatch, match=next(iter(change))):
        f.predict(val, *val.eval_points())
