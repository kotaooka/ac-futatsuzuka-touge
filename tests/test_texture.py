import numpy as np
from PIL import Image

from futatsuzuka.texture import dds, read_dds_levels


def back(a):
    return np.asarray(read_dds_levels(dds(Image.fromarray(a.astype(np.uint8))), images=True)[0].convert("RGB")).astype(int)


def test_red_and_grey_of_the_same_brightness_stay_apart_in_grain():
    a = np.full((128, 128, 3), 100.0)
    a[:, 62:] = (136, 80, 70)
    a = (a * (1 + 0.05 * np.random.default_rng(1).normal(size=(128, 128, 1)))).clip(0, 255).astype(int)
    wrong = np.abs((back(a) - a)[:, 56:68] @ [1, -1, 0])
    assert wrong.mean() < 3 and wrong.max() < 30


def test_flat_and_shaded_pictures_come_back():
    flat = np.full((8, 8, 3), (40, 120, 200))
    assert np.abs(back(flat) - flat).max() <= 8
    ramp = np.repeat(np.arange(64)[None, :, None] * 4, 64, 0) * np.array([1.0, 0.8, 0.6])
    assert np.abs(back(ramp) - ramp).mean() <= 4


def test_all_levels_are_there_down_to_one_pixel():
    sizes = read_dds_levels(dds(Image.new("RGB", (32, 8))))
    assert sizes[0] == (32, 8) and sizes[-1] == (1, 1) and len(sizes) == 6
