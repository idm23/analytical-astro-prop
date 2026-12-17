"""Gravity field files written from a known random field, in each format, and a Unix
``compress`` encoder: the inputs of the reader tests (here and against Orekit)."""

import gzip
from pathlib import Path

import numpy as np

from analytical_astro_prop.harmonics.field import norm_factor
from analytical_astro_prop.types import FloatArray

MU, AE = 3.986004415e14, 6378136.3          # SI, as the files hold them
N = 12


def random_field(seed: int = 0, degree: int = N) -> tuple[FloatArray, FloatArray]:
    """Random normalized coefficients that fall off with degree, as a real field's do."""
    rng = np.random.default_rng(seed)
    c_nm, s_nm = np.zeros((degree + 1, degree + 1)), np.zeros((degree + 1, degree + 1))
    c_nm[0, 0] = 1.0
    for n in range(2, degree + 1):
        for m in range(n + 1):
            c_nm[n, m] = rng.normal() * 1e-6 / n ** 2
            s_nm[n, m] = rng.normal() * 1e-6 / n ** 2 if m else 0.0
    c_nm[2, 0] = -4.84165e-4
    return c_nm, s_nm


def _e(x: float, digits: int = 14) -> str:
    return f"{x:.{digits}E}"


def icgem1(c_nm: FloatArray, s_nm: FloatArray, d_c: FloatArray, d_s: FloatArray, a_c: FloatArray,
           a_s: FloatArray) -> str:
    """ICGEM 1.0 with gfct/trnd/acos/asin (period 1 year) to degree 4."""
    lines = ["generated for tests", "begin_of_head", "product_type gravity_field",
             f"earth_gravity_constant {MU:.10E}", f"radius {AE:.10E}", f"max_degree {N}",
             "errors formal", "tide_system tide_free", "norm fully_normalized", "end_of_head"]
    for n in range(N + 1):
        for m in range(n + 1):
            if n <= 4 and n >= 2:
                lines.append(f"gfct {n} {m} {_e(c_nm[n, m])} {_e(s_nm[n, m])} 1e-12 1e-12 20050101")
                lines.append(f"trnd {n} {m} {_e(d_c[n, m])} {_e(d_s[n, m])} 1e-13 1e-13")
                lines.append(f"acos {n} {m} {_e(a_c[n, m])} {_e(a_s[n, m])} 1e-13 1e-13 1.0")
                lines.append(f"asin {n} {m} {_e(-a_s[n, m])} {_e(a_c[n, m])} 1e-13 1e-13 1.0")
            else:
                lines.append(f"gfc {n} {m} {_e(c_nm[n, m])} {_e(s_nm[n, m])} 1e-12 1e-12")
    return "\n".join(lines) + "\n"


def icgem2(c_nm: FloatArray, s_nm: FloatArray, d_c: FloatArray, d_s: FloatArray) -> str:
    """ICGEM 2.0: degree 2 and 3 as two yearly pieces, each with its own trend."""
    lines = ["begin_of_head", "format icgem2.0", "product_type gravity_field",
             f"earth_gravity_constant {MU:.10E}", f"radius {AE:.10E}", f"max_degree {N}",
             "errors formal", "tide_system zero_tide", "norm fully_normalized", "end_of_head"]
    spans = [("20250101.0000", "20260101.0000", 0.0), ("20260101.0000", "20270101.0000", 1e-9)]
    for n in range(N + 1):
        for m in range(n + 1):
            if 2 <= n <= 3:
                for t0, t1, jump in spans:
                    lines.append(f"gfct {n} {m} {_e(c_nm[n, m] + jump)} {_e(s_nm[n, m])} 0 0 {t0} {t1}")
                    lines.append(f"trnd {n} {m} {_e(d_c[n, m])} {_e(d_s[n, m])} 0 0 {t0} {t1}")
            else:
                lines.append(f"gfc {n} {m} {_e(c_nm[n, m])} {_e(s_nm[n, m])} 0 0")
    return "\n".join(lines) + "\n"


def shm(c_nm: FloatArray, s_nm: FloatArray, d_c: FloatArray, d_s: FloatArray, normalized: bool = True) -> str:
    """The field as an SHM file, with rates to degree 4."""
    head = "FIRST " + " " * 43 + "SHM    " + " generated for tests"
    kind = "fully normalized" if normalized else "unnormalized"
    lines = [head, f"EARTH {MU:.10E} {AE:.10E}", f"SHM {N:5d} {N:5d} {kind} exclusive permanent tide"]
    for n in range(N + 1):
        for m in range(n + 1):
            f = 1.0 if normalized else norm_factor(n, m)
            lines.append(f"GRCOEF {n:3d} {m:3d} {_e(c_nm[n, m] * f)} {_e(s_nm[n, m] * f)} 1.0E-12 1.0E-12")
            if 2 <= n <= 3:
                lines.append(f"GRDOTA {n:3d} {m:3d} {_e(d_c[n, m] * f)} {_e(d_s[n, m] * f)} 1.0E-13 1.0E-13 19970101")
    return "\n".join(lines) + "\n"


def egm(c_nm: FloatArray, s_nm: FloatArray) -> str:
    """The field as an EGM file."""
    lines = []
    for n in range(2, N + 1):
        for m in range(n + 1):
            lines.append(f"{n:4d} {m:4d} {_e(c_nm[n, m]).replace('E', 'D')} "
                         f"{_e(s_nm[n, m]).replace('E', 'D')}  0.1000D-10  0.1000D-10")
    return "\n".join(lines) + "\n"


def sha(c_nm: FloatArray, s_nm: FloatArray) -> str:
    """The field as an SHA file."""
    lines = [f"{MU:.13E} {AE:.13E} {N} {N}"]
    for n in range(2, N + 1):
        for m in range(n + 1):
            lines.append(f"{n} {m} {_e(c_nm[n, m])} {_e(s_nm[n, m])} 1.0E-12 1.0E-12")
    return "\n".join(lines) + "\n"


def grgs(c_nm: FloatArray, s_nm: FloatArray, d_c: FloatArray, d_s: FloatArray) -> str:
    """The field as a GRGS file, with its DOT lines."""
    lines = ["FIELD - generated for tests", "   AE                  1/F                 GM                 OMEGA",
             f"{_e(AE)} {_e(298.257)} {_e(MU)} {_e(7.292115e-5)}",
             "REFERENCE DATE :   2004.00", f"MAXIMAL DEGREE :   {N}     Sigmas calibrated",
             "L  M DOT     CBAR                SBAR             SIGMA C      SIGMA S  LIB"]
    for n in range(N + 1):
        for m in range(n + 1):
            lines.append(f"{n:3d}{m:3d}    {_e(c_nm[n, m])} {_e(s_nm[n, m])} {_e(1e-12, 4)} {_e(1e-12, 4)}")
            if 2 <= n <= 3:
                lines.append(f"{n:3d}{m:3d}DOT {_e(d_c[n, m])} {_e(d_s[n, m])} {_e(1e-13, 4)} {_e(1e-13, 4)}")
    return "\n".join(lines) + "\n"


class _BitWriter:
    """Codes packed least significant bit first into bytes, as ``compress`` writes them."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.acc = 0            # bits not yet written out
        self.nbits = 0          # how many
        self.pos = 0            # bits written in all, padding included

    def put(self, code: int, bits: int) -> None:
        """``code`` in ``bits`` bits."""
        self.acc |= code << self.nbits
        self.skip(bits)

    def skip(self, bits: int) -> None:
        """``bits`` more bits: zeros, or the code just put."""
        self.nbits += bits
        self.pos += bits
        while self.nbits >= 8:
            self.buf.append(self.acc & 0xFF)
            self.acc >>= 8
            self.nbits -= 8

    def finish(self) -> bytes:
        """The bytes, the last one padded with zeros."""
        if self.nbits:
            self.buf.append(self.acc & 0xFF)
        return bytes(self.buf)


def unix_compress(data: bytes, max_bits: int = 16) -> bytes:
    """Unix ``compress`` (LZW, block mode, no CLEAR codes emitted)."""
    out = _BitWriter()
    table = {bytes([i]): i for i in range(256)}
    free, bits, group_start = 257, 9, 0
    w = b""
    for byte in data:
        wc = w + bytes([byte])
        if wc in table:
            w = wc
            continue
        out.put(table[w], bits)
        if free > (1 << bits) - 1 and bits < max_bits:
            # a wider code starts a new group of eight: pad the current one with zeros
            out.skip((-(out.pos - group_start)) % (bits * 8))
            group_start = out.pos
            bits += 1
        if free < (1 << max_bits):
            table[wc] = free
            free += 1
        w = bytes([byte])
    if w:
        out.put(table[w], bits)
    return bytes([0x1F, 0x9D, 0x80 | max_bits]) + out.finish()


def all_files(tmp_path: Path) -> tuple[dict[str, Path],
              tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]]:
    """``{name: (path, kind)}`` for every format, and compressed copies."""
    c_nm, s_nm = random_field(0)
    d_c, d_s = random_field(1)
    a_c, a_s = random_field(2)
    d_c, d_s, a_c, a_s = d_c * 1e-5, d_s * 1e-5, a_c * 1e-5, a_s * 1e-5
    for arr in (d_c, d_s, a_c, a_s):
        arr[:2] = 0.0                     # time terms from degree 2
    texts = {"test.gfc": icgem1(c_nm, s_nm, d_c, d_s, a_c, a_s), "test2.gfc": icgem2(c_nm, s_nm, d_c, d_s),
             "eigen_test_coef": shm(c_nm, s_nm, d_c, d_s), "eigen_unnorm_coef": shm(c_nm, s_nm, d_c, d_s, False),
             "egm96_to12_test": egm(c_nm, s_nm), "sha.test": sha(c_nm, s_nm), "grim5_test": grgs(c_nm, s_nm, d_c, d_s)}
    out = {}
    for name, text in texts.items():
        p = tmp_path / name
        p.write_text(text)
        out[name] = p
    raw = texts["test.gfc"].encode()
    (tmp_path / "test.gfc.gz").write_bytes(gzip.compress(raw))
    (tmp_path / "test.gfc.Z").write_bytes(unix_compress(raw))
    out["test.gfc.gz"] = tmp_path / "test.gfc.gz"
    out["test.gfc.Z"] = tmp_path / "test.gfc.Z"
    return out, (c_nm, s_nm, d_c, d_s, a_c, a_s)
