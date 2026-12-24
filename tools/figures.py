import argparse
import io
import pickle
import sys
import zipfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import survey
from futatsuzuka.grid import mosaic
from futatsuzuka.source import load_map, road_line

CACHE = ROOT / "cache"
EDGE, OSM, GROUND = "#00d5ff", "#ff9d2e", "#3d4a3f"
PHOTO = "Aerial photo and point cloud: Tokyo Digital Twin Project point cloud data (Tokyo Metropolitan Government, CC BY 4.0)"
SOURCE = "Elevation: Tokyo Digital Twin Project point cloud data (Tokyo Metropolitan Government, CC BY 4.0)"


def shade(z, cell, azimuth=315.0, altitude=45.0):
    dy, dx = np.gradient(z, cell)
    slope, aspect = np.pi / 2 - np.arctan(np.hypot(dx, dy)), np.arctan2(dy, -dx)
    a, h = np.radians(360.0 - azimuth + 90.0), np.radians(altitude)
    return np.clip(np.sin(h) * np.sin(slope) + np.cos(h) * np.cos(slope) * np.cos(a - aspect), 0, 1)


def plan(road, dem, osm, first, last, out, margin=45.0):
    k = (road.s >= first) & (road.s <= last)
    west, south = road.centre[k].min(0) - margin
    east, north = road.centre[k].max(0) + margin
    r0, c0 = (int(v) for v in dem.index(west, north))
    r1, c1 = (int(v) for v in dem.index(east, south))
    z = dem.array[r0:r1, c0:c1]
    fig, ax = plt.subplots(figsize=(11, 11 * z.shape[0] / z.shape[1]), dpi=130)
    ax.imshow(shade(np.nan_to_num(z, nan=np.nanmin(z)), dem.cell), cmap="gray", extent=(west, east, south, north), vmin=0.15, vmax=1.0)
    ax.plot(*osm.T, color=OSM, lw=1.6, ls="--", label="OpenStreetMap centre line")
    for i, side in enumerate((road.left, road.right)):
        ax.plot(*side.T, color=EDGE, lw=1.3, label="Road edges found from the elevation data" if i == 0 else None)
    ax.plot([west + 12, west + 62], [south + 12, south + 12], color="white", lw=3)
    ax.text(west + 37, south + 16, "50 m", color="white", ha="center", fontsize=11)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_axis_off()
    ax.legend(loc="upper right", framealpha=0.85, fontsize=10)
    ax.set_title("0.25 m elevation grid (hillshade) with the road taken from it", fontsize=12)
    fig.text(0.5, 0.012, SOURCE + ". © OpenStreetMap contributors (ODbL)", ha="center", fontsize=8, color="#444")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def sections(road, dem, spots, out, reach=9.0):
    fig, axes = plt.subplots(len(spots), 1, figsize=(10, 3.1 * len(spots)), dpi=130)
    across = np.arange(-reach, reach + 0.01, 0.125)
    span = np.linspace(0, 1, road.heights.shape[1])
    for ax, s in zip(np.atleast_1d(axes), spots):
        i = int(np.argmin(abs(road.s - s)))
        left, right, centre = road.left[i], road.right[i], road.centre[i]
        way = (left - right) / np.hypot(*(left - right))
        points = centre + across[:, None] * way
        ground = dem.sample(points[:, 0], points[:, 1])
        base = float(np.interp(0.5, span, road.heights[i]))
        a, b = float((right - centre) @ way), float((left - centre) @ way)
        ax.fill_between(across, ground - base, -4, color=GROUND, alpha=0.25)
        ax.plot(across, ground - base, color=GROUND, lw=1.4, label="Elevation data (0.25 m grid)")
        ax.plot(a + (b - a) * span, road.heights[i] - base, color=EDGE, lw=3, label="Road surface in the track")
        for x in (a, b):
            ax.axvline(x, color=EDGE, lw=0.9, ls=":")
        ax.text((a + b) / 2, 0.45, f"{b - a:.1f} m", ha="center", color="#007a94", fontsize=11, weight="bold")
        ax.set_title(f"{road.s[i]:.0f} m from the T-junction (looking downhill)", fontsize=10, loc="left")
        ax.set_ylim(-3.2, 3.2)
        ax.set_xlim(-reach, reach)
        ax.set_aspect("equal")
        ax.set_ylabel("height (m)")
        ax.grid(color="#ccc", lw=0.5)
    np.atleast_1d(axes)[0].legend(loc="upper right", fontsize=9, framealpha=0.9)
    np.atleast_1d(axes)[-1].set_xlabel("distance across the road (m): right ← → left")
    fig.text(0.5, 0.006, SOURCE, ha="center", fontsize=8, color="#444")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def window(road, first, last, margin):
    k = (road.s >= first) & (road.s <= last)
    return (*(road.centre[k].min(0) - margin), *(road.centre[k].max(0) + margin)), k


def photo(box, scale=10):
    west, south, east, north = box
    Image.MAX_IMAGE_PIXELS = None
    out = Image.new("RGB", (int((east - west) * scale), int((north - south) * scale)))
    for path in sorted((CACHE / "ortho").glob("*.zip")):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith((".tif", ".tiff")))
            im = Image.open(io.BytesIO(z.read(name)))
        px, tie = im.tag_v2[33550][0], im.tag_v2[33922]
        tx, ty = tie[3], tie[4]
        if tx > east or tx + im.size[0] * px < west or ty < south or ty - im.size[1] * px > north:
            continue
        a = [(west - tx) / px, (ty - north) / px, (east - tx) / px, (ty - south) / px]
        b = [max(int(a[0]), 0), max(int(a[1]), 0), min(int(a[2]) + 1, im.size[0]), min(int(a[3]) + 1, im.size[1])]
        size = (int((b[2] - b[0]) * px * scale), int((b[3] - b[1]) * px * scale))
        if min(size) < 1:
            continue
        out.paste(im.crop(b).convert("RGB").resize(size, Image.LANCZOS), (int((b[0] - a[0]) * px * scale), int((b[1] - a[1]) * px * scale)))
    return out


def marks(ax, road, k, step, colour):
    for i in np.flatnonzero(k):
        if i and int(road.s[i] // step) != int(road.s[i - 1] // step):
            ax.plot(*np.array([road.left[i], road.right[i]]).T, color=colour, lw=1.0)
            ax.annotate(f"{road.s[i] // step * step:.0f}", road.right[i], color=colour, fontsize=8, xytext=(3, -9), textcoords="offset points")


def aerial(road, first, last, out, margin=45.0):
    box, k = window(road, first, last, margin)
    west, south, east, north = box
    fig, ax = plt.subplots(figsize=(12, 12 * (north - south) / (east - west)), dpi=130)
    ax.imshow(photo(box), extent=(west, east, south, north))
    ax.plot(*road.left[k].T, color="#ff4a3d", lw=1.2, label="Left edge of the road in the track")
    ax.plot(*road.right[k].T, color=EDGE, lw=1.2, label="Right edge")
    marks(ax, road, k, 20, "#ffe600")
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_axis_off()
    ax.legend(loc="upper right", framealpha=0.85, fontsize=9)
    ax.set_title("Road edges of the track over the aerial photo (numbers: metres from the T-junction)", fontsize=11)
    fig.text(0.5, 0.012, PHOTO, ha="center", fontsize=8, color="#444")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor="white", pil_kwargs={"quality": 88})
    plt.close(fig)


def cloud(road, dem, first, last, out, margin=24.0, top=6.0):
    box, k = window(road, first, last, margin)
    west, south, east, north = box
    parts = []
    for path in sorted(CACHE.glob("crop_*.npy")):
        p = np.load(path, mmap_mode="r")
        keep = (p[:, 0] > west) & (p[:, 0] < east) & (p[:, 1] > south) & (p[:, 1] < north)
        parts.append(np.asarray(p[keep, :3]))
    p = np.concatenate(parts)
    high = np.clip(p[:, 2] - dem.sample(p[:, 0], p[:, 1]), 0, top)
    tall = high >= top
    order = np.argsort(high[~tall])
    low = p[~tall][order]
    fig, ax = plt.subplots(figsize=(11, 11 * (north - south) / (east - west)), dpi=130)
    ax.set_facecolor("#101418")
    ax.scatter(p[tall, 0], p[tall, 1], color="#27402c", s=1.0, linewidths=0, rasterized=True)
    dots = ax.scatter(low[:, 0], low[:, 1], c=high[~tall][order], s=2.0, cmap="turbo", vmin=0, vmax=top, linewidths=0, rasterized=True)
    for side in (road.left, road.right):
        ax.plot(*side[k].T, color="white", lw=1.0)
    marks(ax, road, k, 20, "white")
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(dots, ax=ax, shrink=0.6, pad=0.01, label="height above the ground (m); dark green: trees above 6 m")
    ax.set_title(f"Laser points seen from above ({len(p):,} points), with the road edges of the track in white", fontsize=11)
    fig.text(0.5, 0.012, PHOTO, ha="center", fontsize=8, color="#444")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor="white", pil_kwargs={"quality": 88})
    plt.close(fig)


def profile(road, out):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_road import national

    middle = road.surface(np.array([0.5]))[:, 0]
    other = national(road.centre[:, 0], road.centre[:, 1])
    good = np.isfinite(other)
    gap = middle[good] - other[good]
    k = np.searchsorted(road.s, np.arange(road.s[0], road.s[-1], 20.0))
    grade = np.abs(np.diff(middle[k])) / np.diff(road.s[k]) * 100
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.4), dpi=130, sharex=True, gridspec_kw={"height_ratios": (3, 1.6, 1.6)})
    axes[0].fill_between(road.s, middle, middle.min() - 15, color=GROUND, alpha=0.15)
    axes[0].plot(road.s[good][::12], other[good][::12], ".", color=OSM, ms=3.5, label="GSI elevation tiles (1 m mesh)")
    axes[0].plot(road.s, middle, color="#007a94", lw=1.6, label="Road surface in the track")
    axes[0].set_ylabel("elevation (m)")
    axes[0].set_ylim(middle.min() - 15, middle.max() + 15)
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].set_title(f"Elevation along the road: {middle.max():.0f} m to {middle.min():.0f} m", fontsize=11, loc="left")
    axes[1].bar(road.s[k][:-1], grade, width=np.diff(road.s[k]), align="edge", color="#007a94", alpha=0.75)
    axes[1].axhline(grade.mean(), color="#444", lw=0.9, ls="--")
    axes[1].text(road.s[-1], grade.mean() + 0.6, f"mean {grade.mean():.1f} %", ha="right", fontsize=9, color="#444")
    axes[1].set_ylabel("gradient per 20 m (%)")
    axes[2].axhspan(-np.percentile(abs(gap), 95), np.percentile(abs(gap), 95), color=EDGE, alpha=0.15)
    axes[2].plot(road.s[good], gap, color="#007a94", lw=0.7)
    axes[2].axhline(0, color="#444", lw=0.8)
    axes[2].set_ylim(-0.5, 0.5)
    axes[2].set_ylabel("track minus GSI (m)")
    axes[2].set_xlabel("distance from the T-junction (m)")
    axes[2].set_title(f"Difference from the GSI elevation: median {np.median(gap):+.2f} m, 95 % of points within {np.percentile(abs(gap), 95):.2f} m (shaded)", fontsize=10, loc="left")
    for ax in axes:
        ax.grid(color="#ccc", lw=0.5)
        ax.set_xlim(road.s[0], road.s[-1])
    fig.text(0.5, 0.006, SOURCE + ". Comparison: GSI elevation tiles (Geospatial Information Authority of Japan)", ha="center", fontsize=8, color="#444")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="README に載せる、標高データと路面を比べた図を作る")
    parser.add_argument("--out", default=str(ROOT / "docs" / "images"))
    parser.add_argument("--span", nargs=2, type=float, default=(560.0, 830.0))
    parser.add_argument("--aerial", nargs=2, type=float, default=(1270.0, 1366.0))
    parser.add_argument("--cloud", nargs=2, type=float, default=(640.0, 740.0))
    parser.add_argument("--sections", nargs="+", type=float, default=(320.0, 840.0, 1250.0))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    road = pickle.loads((CACHE / "road.pkl").read_bytes())["road"]
    dem = mosaic(CACHE / "grd25", *survey.box(road.centre, 80))
    osm = np.asarray(road_line(*load_map(CACHE / "osm.json")))
    plan(road, dem, osm, *args.span, out / "elevation-and-road.jpg")
    aerial(road, *args.aerial, out / "aerial-and-road.jpg")
    cloud(road, dem, *args.cloud, out / "point-cloud.jpg")
    profile(road, out / "elevation-profile.png")
    sections(road, dem, args.sections, out / "cross-sections.png")
    print(out)


if __name__ == "__main__":
    main()
