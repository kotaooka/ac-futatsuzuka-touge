import io
import struct

import numpy as np
from PIL import Image

HEADER = 128


def bleed(rgba, rounds=12):
    a = rgba.astype(np.float32)
    known = a[..., 3] > 100
    if known.all() or not known.any():
        return rgba
    colour = np.where(known[..., None], a[..., :3], 0)
    weight = known.astype(np.float32)
    out, filled = colour.copy(), known.copy()
    for _ in range(rounds):
        total, count = np.zeros_like(colour), np.zeros_like(weight)
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            total += np.roll(out * filled[..., None], step, axis)
            count += np.roll(filled.astype(np.float32), step, axis)
        new = ~filled & (count > 0)
        out[new] = total[new] / count[new][:, None]
        filled |= new
    out[~filled] = a[..., :3][known].mean(0)
    return np.dstack([out, a[..., 3]]).clip(0, 255).astype(np.uint8)


def level(image, size, cutout, share):
    small = Image.merge("RGBA", [c.resize(size, Image.BOX) for c in image.split()])
    if cutout is None:
        return small
    a = np.asarray(small).astype(np.float32)
    edge = np.quantile(a[..., 3], 1 - share)
    if 0 < edge:
        a[..., 3] = np.clip(a[..., 3] * (255 * cutout + 1) / edge, 0, 255)
    return Image.fromarray(a.astype(np.uint8))


def packed(colour):
    r, g, b = np.rint(np.clip(colour, 0, 255) / 255 * [31, 63, 31]).astype(np.uint16).T
    return r << 11 | g << 5 | b


def unpacked(word):
    return np.stack([(word >> 11) / 31, (word >> 5 & 63) / 63, (word & 31) / 31], -1).astype(np.float32) * 255


def two_colours(a):
    h, w = a.shape[:2]
    p = a.reshape(h // 4, 4, w // 4, 4, 3).swapaxes(1, 2).reshape(-1, 16, 3).astype(np.float32)
    middle = p.mean(1, keepdims=True)
    d = p - middle
    spread = np.einsum("nki,nkj->nij", d, d)
    axis = spread[np.arange(len(p)), np.einsum("nii->ni", spread).argmax(1)] + 1e-6
    for _ in range(6):
        axis = np.einsum("nij,nj->ni", spread, axis / np.abs(axis).max(1, keepdims=True)) + 1e-6
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    along = np.einsum("nki,ni->nk", d, axis)
    low, high = along.min(1, keepdims=True), along.max(1, keepdims=True)
    inset = (high - low) / 32
    a, b = packed(middle[:, 0] + axis * (high - inset)), packed(middle[:, 0] + axis * (low + inset))
    a, b = np.maximum(a, b), np.minimum(a, b)
    first, last = unpacked(a), unpacked(b)
    palette = np.stack([first, last, (2 * first + last) / 3, (first + 2 * last) / 3], 1)
    pick = ((p[:, :, None] - palette[:, None]) ** 2).sum(-1).argmin(-1).astype(np.uint32)
    pick[a == b] = 0
    out = np.empty(len(p), dtype=[("a", "<u2"), ("b", "<u2"), ("pick", "<u4")])
    out["a"], out["b"] = a, b
    out["pick"] = (pick << (2 * np.arange(16, dtype=np.uint32))).sum(1, dtype=np.uint32)
    return out.tobytes()


def blocks(image, kind):
    w, h = image.size
    if w % 4 or h % 4:
        full = Image.new(image.mode, (max(4, w), max(4, h)))
        full.paste(image.resize(full.size, Image.NEAREST))
        image = full
    if kind == "DXT1":
        return two_colours(np.asarray(image.convert("RGB")))
    out = io.BytesIO()
    image.save(out, "DDS", pixel_format=kind)
    return out.getvalue()[HEADER:]


def dds(image, cutout=None):
    alpha = image.mode == "RGBA"
    image = image.convert("RGBA")
    if cutout is not None:
        image = Image.fromarray(bleed(np.asarray(image)))
        share = (np.asarray(image)[..., 3] > 255 * cutout).mean()
    else:
        share = None
    kind = "DXT5" if alpha else "DXT1"
    w, h = image.size
    if w & (w - 1) or h & (h - 1):
        raise ValueError(f"texture size must be a power of two, got {w}x{h}")
    body, count = [], 0
    while True:
        here = image if count == 0 else level(image, (w, h), cutout, share)
        body.append(blocks(here, kind))
        count += 1
        if w == h == 1:
            break
        w, h = max(1, w // 2), max(1, h // 2)
    w, h = image.size
    size = max(1, w // 4) * max(1, h // 4) * (16 if alpha else 8)
    head = struct.pack("<4s7I44x", b"DDS ", 124, 0xA1007, h, w, size, 0, count)
    head += struct.pack("<2I4s5I", 32, 4, kind.encode(), 0, 0, 0, 0, 0)
    head += struct.pack("<5I", 0x401008, 0, 0, 0, 0)
    return head + b"".join(body)


def read_dds_levels(data, images=False):
    h, w = struct.unpack_from("<II", data, 12)
    count = struct.unpack_from("<I", data, 28)[0]
    unit = 8 if data[84:88] == b"DXT1" else 16
    out, at = [], HEADER
    for _ in range(count):
        size = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * unit
        if images:
            head = bytearray(data[:HEADER])
            struct.pack_into("<II", head, 12, h, w)
            struct.pack_into("<I", head, 28, 1)
            out.append(Image.open(io.BytesIO(bytes(head) + data[at : at + size])).convert("RGBA"))
        else:
            out.append((w, h))
        at += size
        w, h = max(1, w // 2), max(1, h // 2)
    return out
