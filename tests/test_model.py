import torch

from tools.model import NUM_FEATURES, PARAMETER_COUNT, WINDOW_SAMPLES, FallCNNLSTM


def test_parameter_count_matches_contract() -> None:
    assert sum(p.numel() for p in FallCNNLSTM().parameters()) == PARAMETER_COUNT


def test_forward_returns_two_logits_per_window() -> None:
    model = FallCNNLSTM().eval()
    with torch.no_grad():
        logits = model(torch.zeros(2, WINDOW_SAMPLES, NUM_FEATURES))
    assert logits.shape == (2, 2)


def test_plan_shapes_through_both_lstms() -> None:
    model = FallCNNLSTM()
    seen = {}
    model.conv2.register_forward_pre_hook(
        lambda _m, args: seen.__setitem__("conv2", tuple(args[0].shape))
    )
    model.lstm1.register_forward_pre_hook(
        lambda _m, args: seen.__setitem__("lstm1", tuple(args[0].shape))
    )
    model.lstm2.register_forward_pre_hook(
        lambda _m, args: seen.__setitem__("lstm2", tuple(args[0].shape))
    )
    with torch.no_grad():
        model(torch.zeros(1, WINDOW_SAMPLES, NUM_FEATURES))
    assert seen == {
        "conv2": (1, 16, 24, 4),
        "lstm1": (1, 42, 32),
        "lstm2": (1, 42, 32),
    }
