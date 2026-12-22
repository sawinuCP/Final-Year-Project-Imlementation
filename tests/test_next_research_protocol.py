"""Guard the input masks and capacity match used by the next study."""

import torch

from scripts.probe_recoverability import masked_view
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
