"""Minimal reader for the game's WZ data files (the 64-bit "Data/" layout: Map/Map/Map0/Map0_000.wz).

Reads directories and .img property trees (ints, strings, vectors, sub-properties). Pictures and
sounds are skipped. Strings here use only the XOR mask (no AES key), which is what this client uses.

    python bot/wzread.py <file.wz>                 # list the .img entries
    python bot/wzread.py <file.wz> 000010000.img   # dump one image's tree (without pictures)
"""
import struct
import sys


class Reader:
    def __init__(self, data):
        self.d = data
        self.p = 0

    def u8(self):
        v = self.d[self.p]; self.p += 1; return v

    def s8(self):
        v = struct.unpack_from("<b", self.d, self.p)[0]; self.p += 1; return v

    def u16(self):
        v = struct.unpack_from("<H", self.d, self.p)[0]; self.p += 2; return v

    def s16(self):
        v = struct.unpack_from("<h", self.d, self.p)[0]; self.p += 2; return v

    def u32(self):
        v = struct.unpack_from("<I", self.d, self.p)[0]; self.p += 4; return v

    def s32(self):
        v = struct.unpack_from("<i", self.d, self.p)[0]; self.p += 4; return v

    def s64(self):
        v = struct.unpack_from("<q", self.d, self.p)[0]; self.p += 8; return v

    def f32(self):
        v = struct.unpack_from("<f", self.d, self.p)[0]; self.p += 4; return v

    def f64(self):
        v = struct.unpack_from("<d", self.d, self.p)[0]; self.p += 8; return v

    def cint(self):
        b = self.s8()
        return self.s32() if b == -128 else b

    def clong(self):
        b = self.s8()
        return self.s64() if b == -128 else b

    def enc_str(self):
        n = self.s8()
        if n == 0:
            return ""
        if n > 0:                                   # UTF-16, mask 0xAAAA upward
            if n == 127:
                n = self.s32()
            out = []
            mask = 0xAAAA
            for _ in range(n):
                out.append(chr((self.u16() ^ mask) & 0xFFFF))
                mask = (mask + 1) & 0xFFFF
            return "".join(out)
        n = -n                                      # ASCII, mask 0xAA upward
        if n == 128:
            n = self.s32()
        raw = self.d[self.p:self.p + n]; self.p += n
        mask = 0xAA
        out = bytearray()
        for c in raw:
            out.append(c ^ mask)
            mask = (mask + 1) & 0xFF
        return out.decode("latin-1")


def _version_hash(v):
    h = 0
    for c in str(v):
        h = (32 * h + ord(c) + 1) & 0xFFFFFFFF
    return h


def _rotl(x, n):
    n &= 31
    return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF


class WzFile:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = f.read()
        r = Reader(self.data)
        if self.data[:4] != b"PKG1":
            raise ValueError("not a WZ file")
        r.p = 12
        self.start = r.u32()
        self.hash = None
        self.entries = None
        # newer clients may or may not write the 2-byte version; try both, and every version
        for skip in (2, 0):
            for v in range(0, 1500):
                try:
                    e = self._read_dir(self.start + skip, _version_hash(v))
                except Exception:
                    continue
                if e and all(self._looks_like_img(x) for x in e if x[0] == "img"):
                    self.hash, self.entries, self.version = _version_hash(v), e, v
                    break
            if self.entries:
                break
        if self.entries is None:
            raise ValueError("couldn't find the version hash")

    def _offset(self, r, h):
        pos = r.p
        o = ((pos - self.start) ^ 0xFFFFFFFF) & 0xFFFFFFFF
        o = (o * h) & 0xFFFFFFFF
        o = (o - 0x581C3F6D) & 0xFFFFFFFF
        o = _rotl(o, o & 0x1F)
        o ^= r.u32()
        return (o + self.start * 2) & 0xFFFFFFFF

    def _read_dir(self, at, h):
        r = Reader(self.data)
        r.p = at
        n = r.cint()
        if not 0 < n < 100000:
            return None
        out = []
        for _ in range(n):
            t = r.u8()
            if t == 1:                                # unknown: skip
                r.s32(); r.s16(); self._offset(r, h); continue
            if t == 2:                                # name stored elsewhere
                so = r.s32()
                keep = r.p
                r.p = self.start + so
                t = r.u8()
                name = r.enc_str()
                r.p = keep
            elif t in (3, 4):
                name = r.enc_str()
            else:
                return None
            size = r.cint()
            r.cint()                                  # checksum
            off = self._offset(r, h)
            if not 0 < off < len(self.data):
                return None
            out.append(("dir" if t == 3 else "img", name, size, off))
        return out

    def _looks_like_img(self, e):
        off = e[3]
        return self.data[off] == 0x73 and self.data[off + 1:off + 2] == bytes([0xF8])  # -8: "Property"

    def names(self):
        return [e[1] for e in self.entries if e[0] == "img"]

    def image(self, name):
        for t, n, size, off in self.entries:
            if n == name:
                return Image(self.data, off).root
        raise KeyError(name)


class Image:
    def __init__(self, data, off):
        self.r = Reader(data)
        self.base = off
        self.r.p = off
        kind = self._str_block()
        assert kind == "Property", kind
        self.r.u16()
        self.root = self._props()

    def _str_block(self):
        r = self.r
        b = r.u8()
        if b in (0x00, 0x73):
            return r.enc_str()
        if b in (0x01, 0x1B):
            o = r.s32()
            keep = r.p
            r.p = self.base + o
            s = r.enc_str()
            r.p = keep
            return s
        raise ValueError(f"bad string block {b:#x} at {r.p - 1}")

    def _props(self):
        r = self.r
        out = {}
        for _ in range(r.cint()):
            name = self._str_block()
            t = r.u8()
            if t == 0:
                v = None
            elif t in (2, 11):
                v = r.s16()
            elif t in (3, 19):
                v = r.cint()
            elif t == 20:
                v = r.clong()
            elif t == 4:
                v = r.f32() if r.u8() == 0x80 else 0.0
            elif t == 5:
                v = r.f64()
            elif t == 8:
                v = self._str_block()
            elif t == 9:
                size = r.u32()
                end = r.p + size
                try:
                    v = self._extended()
                except Exception:
                    v = "<unreadable>"
                r.p = end
            else:
                raise ValueError(f"unknown property type {t} for {name!r} at {r.p - 1}")
            out[name] = v
        return out

    def _extended(self):
        r = self.r
        kind = self._str_block()
        if kind == "Property":
            r.u16()
            return self._props()
        if kind == "Shape2D#Vector2D":
            return (r.cint(), r.cint())
        if kind == "UOL":
            r.u8()
            return ("uol", self._str_block())
        if kind == "Canvas":
            # a picture: its size only (pixels skipped). Layout: a byte, a has-properties byte
            # (then 2 bytes + a property list), then width and height as compressed ints.
            try:
                r.u8()
                if r.u8() == 1:
                    r.u16()
                    self._props()
                w, h = r.cint(), r.cint()
                fmt = r.cint()
                scale = r.u8()
                r.s32()                                  # (0)
                size = r.s32()
                # where the compressed pixels are: decode_canvas() reads them when asked
                return ("canvas", w, h, fmt, scale, r.p, size)
            except Exception:
                return "<Canvas>"
        return f"<{kind}>"                              # Sound_DX8, Convex2D: not needed


def decode_canvas(data, canvas):
    """A canvas property's pixels as an RGBA numpy array (h, w, 4), or None. Supports the
    formats minimaps use: 1 = BGRA4444, 2 = BGRA8888, 513 = RGB565 (all zlib-compressed)."""
    import zlib
    import numpy as np
    _, w, h, fmt, scale, at, size = canvas
    raw = data[at:at + size]
    if raw[:1] == bytes([0]):
        raw = raw[1:]
    try:
        px = zlib.decompress(raw)
    except zlib.error:
        try:
            px = zlib.decompressobj().decompress(raw[2:] if raw[:1] != bytes([0x78]) else raw)
        except zlib.error:
            return None
    fmt_full = fmt + scale
    if fmt_full == 1:                                     # BGRA4444
        a = np.frombuffer(px[: w * h * 2], np.uint8).reshape(h, w, 2)
        b = (a[..., 0] & 0x0F) * 17
        g = (a[..., 0] >> 4) * 17
        r_ = (a[..., 1] & 0x0F) * 17
        al = (a[..., 1] >> 4) * 17
        return np.dstack([r_, g, b, al]).astype(np.uint8)
    if fmt_full == 2:                                     # BGRA8888
        a = np.frombuffer(px[: w * h * 4], np.uint8).reshape(h, w, 4)
        return a[..., [2, 1, 0, 3]].copy()
    if fmt_full == 513:                                   # RGB565
        v = np.frombuffer(px[: w * h * 2], np.uint16).reshape(h, w).astype(np.uint32)
        r_ = ((v >> 11) & 0x1F) * 255 // 31
        g = ((v >> 5) & 0x3F) * 255 // 63
        b = (v & 0x1F) * 255 // 31
        return np.dstack([r_, g, b, np.full_like(r_, 255)]).astype(np.uint8)
    return None


def dump(node, indent=0, out=sys.stdout):
    for k, v in node.items():
        if isinstance(v, dict):
            print("  " * indent + f"{k}/", file=out)
            dump(v, indent + 1, out)
        else:
            print("  " * indent + f"{k} = {v!r}", file=out)


if __name__ == "__main__":
    wz = WzFile(sys.argv[1])
    if len(sys.argv) > 2:
        dump(wz.image(sys.argv[2]))
    else:
        print(f"version {wz.version}, {len(wz.names())} images")
        print(" ".join(wz.names()))
