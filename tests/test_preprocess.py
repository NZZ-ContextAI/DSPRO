import numpy as np
import pytest
from PIL import Image

from ocr.preprocess import preprocess


def _page_with_show_through():
    """White paper, a darker gradient (uneven light), faint grey show-through and black ink."""
    g = np.full((160, 600), 230.0)
    g -= np.linspace(0, 60, 600)[None, :]  # paper gets darker to the right
    g[40:50, 50:550] -= 35  # faint show-through stripe
    g[100:110, 50:550] = 20  # ink
    return Image.fromarray(g.clip(0, 255).astype(np.uint8))


def test_sauvola_keeps_ink_and_drops_show_through():
    out = np.asarray(preprocess(_page_with_show_through(), "norm+sauvola"))
    assert set(np.unique(out)) <= {0, 255}
    assert out[102:108, 60:540].mean() < 30  # ink stays black
    assert out[42:48, 60:540].mean() > 200  # show-through becomes paper


def test_norm_evens_out_the_background():
    out = np.asarray(preprocess(_page_with_show_through(), "norm"), dtype=float)
    assert abs(out[10:30, 40:80].mean() - out[10:30, 520:560].mean()) < 10


def test_unknown_step():
    with pytest.raises(ValueError):
        preprocess(Image.new("L", (10, 10)), "norm+blur")


def _two_columns(rule: bool, header: bool = False):
    """Two blocks of 'text' (dark dashes) left and right of a gutter at x=300, optional full-width header."""
    g = np.full((200, 600), 235.0)
    for y in range(60 if header else 10, 190, 14):
        g[y:y + 3, 20:280] = 20  # left column line
        g[y:y + 3, 320:580] = 20  # right column line
    if rule:
        g[:, 299:302] = 30
    if header:
        for y in range(5, 50, 12):
            g[y:y + 6, 20:580] = 20  # lines running across the whole width
    return Image.fromarray(g.astype(np.uint8))


@pytest.mark.parametrize("rule", [True, False])
def test_split_columns_finds_rule_or_gap(rule):
    from ocr.preprocess import split_columns

    blocks = split_columns(_two_columns(rule))
    assert len(blocks) == 2 and 280 <= blocks[0].width <= 320  # anywhere inside the gutter


def test_split_columns_keeps_full_width_header_on_top():
    from ocr.preprocess import split_columns

    blocks = split_columns(_two_columns(rule=True, header=True))
    assert len(blocks) == 3 and blocks[0].width == 600 and 40 <= blocks[0].height <= 70


def test_single_column_is_not_split():
    from ocr.preprocess import split_columns

    g = np.full((200, 600), 235.0)
    for y in range(10, 190, 12):
        g[y:y + 6, 20:580] = 20
    assert len(split_columns(Image.fromarray(g.astype(np.uint8)))) == 1
