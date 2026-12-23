"""Guard the input masks and capacity match used by the next study."""

import torch

from scripts.probe_recoverability import masked_view
from scripts.compare_signal_preserving_routes import observed, train_view
from scripts.evaluate_sensor_consistency_fallback import consistency_score
from src.data_engine.shortcut_injector import SyntheticShortcutInjector
from src.stage1_state_constructor.viae_module import ActiveVIAE


def test_recoverability_views_keep_only_allowed_channels():
    injector = SyntheticShortcutInjector(channel_idx=0)
    injector.cue_mode = "replace"
    injector.mask_target_history = True
    x = torch.randn(2, 96, 7)
    proxy = masked_view(x, injector, "proxy_only")
    others = masked_view(x, injector, "other_sensors")
    both = masked_view(x, injector, "proxy_and_other")
    assert torch.count_nonzero(proxy[..., 1:]) == 0
    assert torch.count_nonzero(others[..., 0]) == 0
    assert torch.count_nonzero(others[..., -1]) == 0
    assert torch.count_nonzero(both[..., -1]) == 0
    assert torch.allclose(proxy[..., 0], both[..., 0])
    assert torch.allclose(others[..., 1:-1], both[..., 1:-1])


def test_no_pica_keeps_encoder_parameter_count_but_changes_input_projection():
    pica = ActiveVIAE(seq_len=12, projection_mode="pica").eval()
    identity = ActiveVIAE(seq_len=12, projection_mode="identity").eval()
    identity.load_state_dict(pica.state_dict())
    x = torch.zeros(2, 12, 7)
    x[..., -1] = 2.0
    z_pica = pica.encode(x, deterministic=True)[0]
    z_identity = identity.encode(x, deterministic=True)[0]
    assert sum(p.numel() for p in pica.parameters()) == sum(p.numel() for p in identity.parameters())
    assert not torch.allclose(z_pica, z_identity)


def test_whole_proxy_dropout_preserves_other_sensors_and_hidden_target():
    injector = SyntheticShortcutInjector(channel_idx=0)
    injector.cue_mode = "replace"
    injector.mask_target_history = True
    x = torch.randn(3, 96, 7)
    kept = train_view(x, injector, dropout=True, probability=0.0)
    dropped = train_view(x, injector, dropout=True, probability=1.0)
    assert torch.allclose(kept, observed(x, injector, "id"))
    assert torch.count_nonzero(dropped[..., 0]) == 0
    assert torch.count_nonzero(dropped[..., -1]) == 0
    assert torch.allclose(dropped[..., 1:-1], kept[..., 1:-1])
    shifted = observed(x, injector, "inversion")
    shifted[..., 0] = 0.0
    assert torch.allclose(shifted, dropped)


def test_sensor_consistency_responds_to_proxy_inversion():
    state = torch.linspace(-1, 1, 96).repeat(2, 1)
    view = torch.zeros(2, 96, 7)
    view[..., 0] = state
    view[..., 1] = state
    view[..., 2] = state
    id_score = consistency_score(view, 0)
    view[..., 0] *= -1
    shifted_score = consistency_score(view, 0)
    assert torch.all(id_score > 0.99)
    assert torch.all(shifted_score < -0.99)
