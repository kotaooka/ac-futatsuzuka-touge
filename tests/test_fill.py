import numpy as np

from futatsuzuka.fill import fill_gaps
from futatsuzuka.grid import Raster


def test_missing_ground_is_closed_and_flat_where_the_road_leaves():
    n = 800
    x = (np.arange(n) + 0.5) * 0.25
    _, north = np.meshgrid(x, 200 - x)
    z = 100 + 0.3 * np.abs(north - 100)
    z[:, :300] = np.nan
    raster = Raster(z.astype(np.float32), 0.0, 200.0, 0.25)
    out = fill_gaps(raster, np.c_[np.arange(50, 75, 0.5), np.full(50, 100.0), np.full(50, 100.0)])
    known = np.isfinite(z)
    assert np.isfinite(out.array).all()
    assert np.array_equal(out.array[known], raster.array[known])
    ahead = out.sample(np.linspace(52, 74, 12), np.full(12, 100.0))
    assert np.abs(ahead - 100).max() < 0.1
    seam = np.abs(out.array[:, 300] - out.array[:, 299])
    assert np.percentile(seam, 95) < 0.8
    assert out.array.max() < z[known].max() + 1
