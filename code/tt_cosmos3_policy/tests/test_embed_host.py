import torch

from tt_cosmos3_policy.arch import DROID
from tt_cosmos3_policy.host import embed


def test_patchify_roundtrip_drops_only_the_pad_row():
    lat = torch.randn(1, 48, 9, 33, 40)
    tok = embed.patchify(lat)
    assert tok.shape == (DROID.vision_tokens, 192)
    assert torch.equal(embed.unpatchify(tok, 9), lat[0])


def test_patch_channel_order_is_channel_last():
    lat = torch.zeros(1, 48, 1, 33, 40)
    lat[0, 5, 0, 1, 0] = 1.0
    tok = embed.patchify(lat)
    assert tok[0].nonzero().flatten().tolist() == [2 * 48 + 5]


def test_rope_tables_interleave_axes():
    pos = torch.stack([torch.full((4,), 7.0), torch.full((4,), 3.0), torch.full((4,), 5.0)])
    cos, sin = embed.rope_tables(pos)
    assert cos.shape == (4, 128)
    inv = 1.0 / (1e8 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    assert torch.allclose(cos[0, 0], torch.cos(7.0 * inv[0]))
    assert torch.allclose(cos[0, 1], torch.cos(3.0 * inv[1]))
    assert torch.allclose(cos[0, 2], torch.cos(5.0 * inv[2]))
    assert torch.allclose(cos[0, 60], torch.cos(7.0 * inv[60]))
    assert torch.equal(cos[:, :64], cos[:, 64:])


def test_text_positions_reduce_to_plain_rope():
    pos = torch.arange(10.0)[None].expand(3, -1)
    cos, _ = embed.rope_tables(pos)
    inv = 1.0 / (1e8 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    assert torch.allclose(cos[:, :64], torch.cos(torch.arange(10.0)[:, None] * inv[None]))
