import numpy as np

from level_map import CHANNELS, level_map
from physics import Level, Wall


def test_map_layout():
    data = level_map(Level())
    assert data.shape == (len(CHANNELS), 96, 128)
    assert data.dtype == np.float32
    layers = dict(zip(CHANNELS, data))
    assert layers["ball"][12, 24] == 1
    assert layers["target"][67, 92] == 1
    assert layers["normal"][95, 57] == 1
    assert not level_map(Level(walls=()))[2:].any()


def test_custom_map():
    walls = (Wall((100, 300), (300, 300), "ice", width=4),
             Wall((80, 100), (140, 100), "spring", spring_height=300),
             Wall((500, 300), (600, 400), "reverse belt"))
    layers = dict(zip(CHANNELS, level_map(Level(walls=walls))))
    assert layers["ice"][48, 30] == 1
    assert layers["width"][48, 30] == 4 / 64
    assert layers["spring"].max() == 0.5
    assert layers["belt_x"][40, 88] < 0
    assert layers["belt_y"][40, 88] < 0
    assert not layers["normal"].any()
