import numpy as np

from futatsuzuka import looks


def test_a_crack_in_the_asphalt_photo_is_filled_with_sound_surface_from_the_same_photo():
    rng = np.random.default_rng(3)
    face = np.repeat(rng.normal(0.4, 0.02, (512, 512, 1)), 3, 2)
    face[250:256] *= 0.3
    healed, _ = looks.mended(face, face, 0.25)
    assert face[250:256].mean() < 0.15 and abs(healed[250:256].mean() - 0.4) < 0.02
    assert np.allclose(healed[20:60], face[20:60], atol=1e-3)
