"""Gravity field files written from a known random field, in each format, and a Unix
``compress`` encoder: the inputs of the reader tests (here and against Orekit)."""

import gzip

import numpy as np

from analytical_astro_prop.gravity import _norm_factor

MU, AE = 3.986004415e14, 6378136.3          # SI, as the files hold them
N = 12


def random_field(seed=0, degree=N):
    rng = np.random.default_rng(seed)
    C, S = np.zeros((degree + 1, degree + 1)), np.zeros((degree + 1, degree + 1))
    C[0, 0] = 1.0
    for n in range(2, degree + 1):
        for m in range(n + 1):
            C[n, m] = rng.normal() * 1e-6 / n ** 2
            S[n, m] = rng.normal() * 1e-6 / n ** 2 if m else 0.0
    C[2, 0] = -4.84165e-4
    return C, S


def _e(x, digits=14):
    return f"{x:.{digits}E}"


def icgem1(C, S, dC, dS, aC, aS):
    """ICGEM 1.0 with gfct/trnd/acos/asin (period 1 year) to degree 4."""
    lines = ["generated for tests", "begin_of_head", "product_type gravity_field",
             f"earth_gravity_constant {MU:.10E}", f"radius {AE:.10E}", f"max_degree {N}",
             "errors formal", "tide_system tide_free", "norm fully_normalized", "end_of_head"]
    for n in range(N + 1):
        for m in range(n + 1):
            if n <= 4 and n >= 2:
                lines.append(f"gfct {n} {m} {_e(C[n, m])} {_e(S[n, m])} 1e-12 1e-12 20050101")
                lines.append(f"trnd {n} {m} {_e(dC[n, m])} {_e(dS[n, m])} 1e-13 1e-13")
                lines.append(f"acos {n} {m} {_e(aC[n, m])} {_e(aS[n, m])} 1e-13 1e-13 1.0")
                lines.append(f"asin {n} {m} {_e(-aS[n, m])} {_e(aC[n, m])} 1e-13 1e-13 1.0")
            else:
                lines.append(f"gfc {n} {m} {_e(C[n, m])} {_e(S[n, m])} 1e-12 1e-12")
    return "\n".join(lines) + "\n"


def icgem2(C, S, dC, dS):
    """ICGEM 2.0: degree 2 and 3 as two yearly pieces, each with its own trend."""
    lines = ["begin_of_head", "format icgem2.0", "product_type gravity_field",
             f"earth_gravity_constant {MU:.10E}", f"radius {AE:.10E}", f"max_degree {N}",
             "errors formal", "tide_system zero_tide", "norm fully_normalized", "end_of_head"]
    spans = [("20250101.0000", "20260101.0000", 0.0), ("20260101.0000", "20270101.0000", 1e-9)]
    for n in range(N + 1):
        for m in range(n + 1):
            if 2 <= n <= 3:
                for t0, t1, jump in spans:
                    lines.append(f"gfct {n} {m} {_e(C[n, m] + jump)} {_e(S[n, m])} 0 0 {t0} {t1}")
                    lines.append(f"trnd {n} {m} {_e(dC[n, m])} {_e(dS[n, m])} 0 0 {t0} {t1}")
            else:
                lines.append(f"gfc {n} {m} {_e(C[n, m])} {_e(S[n, m])} 0 0")
    return "\n".join(lines) + "\n"


def shm(C, S, dC, dS, normalized=True):
    head = "FIRST " + " " * 43 + "SHM    " + " generated for tests"
    kind = "fully normalized" if normalized else "unnormalized"
    lines = [head, f"EARTH {MU:.10E} {AE:.10E}", f"SHM {N:5d} {N:5d} {kind} exclusive permanent tide"]
    for n in range(N + 1):
        for m in range(n + 1):
            f = 1.0 if normalized else _norm_factor(n, m)
            lines.append(f"GRCOEF {n:3d} {m:3d} {_e(C[n, m] * f)} {_e(S[n, m] * f)} 1.0E-12 1.0E-12")
            if 2 <= n <= 3:
                lines.append(f"GRDOTA {n:3d} {m:3d} {_e(dC[n, m] * f)} {_e(dS[n, m] * f)} 1.0E-13 1.0E-13 19970101")
    return "\n".join(lines) + "\n"


def egm(C, S):
    lines = []
    for n in range(2, N + 1):
        for m in range(n + 1):
            lines.append(f"{n:4d} {m:4d} {_e(C[n, m]).replace('E', 'D')} "
                         f"{_e(S[n, m]).replace('E', 'D')}  0.1000D-10  0.1000D-10")
    return "\n".join(lines) + "\n"


def sha(C, S):
    lines = [f"{MU:.13E} {AE:.13E} {N} {N}"]
    for n in range(2, N + 1):
        for m in range(n + 1):
            lines.append(f"{n} {m} {_e(C[n, m])} {_e(S[n, m])} 1.0E-12 1.0E-12")
    return "\n".join(lines) + "\n"


def grgs(C, S, dC, dS):
    lines = ["FIELD - generated for tests", "   AE                  1/F                 GM                 OMEGA",
             f"{_e(AE)} {_e(298.257)} {_e(MU)} {_e(7.292115e-5)}",
             "REFERENCE DATE :   2004.00", f"MAXIMAL DEGREE :   {N}     Sigmas calibrated",
             "L  M DOT     CBAR                SBAR             SIGMA C      SIGMA S  LIB"]
    for n in range(N + 1):
        for m in range(n + 1):
            lines.append(f"{n:3d}{m:3d}    {_e(C[n, m])} {_e(S[n, m])} {_e(1e-12, 4)} {_e(1e-12, 4)}")
            if 2 <= n <= 3:
                lines.append(f"{n:3d}{m:3d}DOT {_e(dC[n, m])} {_e(dS[n, m])} {_e(1e-13, 4)} {_e(1e-13, 4)}")
    return "\n".join(lines) + "\n"


def unix_compress(data, max_bits=16):
    """Unix ``compress`` (LZW, block mode, no CLEAR codes emitted)."""
    out_bits, nbits = 0, 0
    buf = bytearray()
    table = {bytes([i]): i for i in range(256)}
    free, bits, group_start = 257, 9, 0
    pos = 0

    def put(code):
        nonlocal out_bits, nbits, pos
        out_bits |= code << nbits
        nbits += bits
        pos += bits
        while nbits >= 8:
            buf.append(out_bits & 0xFF)
            out_bits >>= 8
            nbits -= 8

    w = b""
    for byte in data:
        wc = w + bytes([byte])
        if wc in table:
            w = wc
            continue
        put(table[w])
        if free > (1 << bits) - 1 and bits < max_bits:
            # a wider code starts a new group of eight: pad the current one with zeros
            pad = (-(pos - group_start)) % (bits * 8)
            nbits += pad
            pos += pad
            while nbits >= 8:
                buf.append(out_bits & 0xFF)
                out_bits >>= 8
                nbits -= 8
            group_start = pos
            bits += 1
        if free < (1 << max_bits):
            table[wc] = free
            free += 1
        w = bytes([byte])
    if w:
        put(table[w])
    if nbits:
        buf.append(out_bits & 0xFF)
    return bytes([0x1F, 0x9D, 0x80 | max_bits]) + bytes(buf)


def all_files(tmp_path):
    """``{name: (path, kind)}`` for every format, and compressed copies."""
    C, S = random_field(0)
    dC, dS = random_field(1)
    aC, aS = random_field(2)
    dC, dS, aC, aS = dC * 1e-5, dS * 1e-5, aC * 1e-5, aS * 1e-5
    for A in (dC, dS, aC, aS):
        A[:2] = 0.0                     # time terms from degree 2
    texts = {"test.gfc": icgem1(C, S, dC, dS, aC, aS), "test2.gfc": icgem2(C, S, dC, dS),
             "eigen_test_coef": shm(C, S, dC, dS), "eigen_unnorm_coef": shm(C, S, dC, dS, False),
             "egm96_to12_test": egm(C, S), "sha.test": sha(C, S), "grim5_test": grgs(C, S, dC, dS)}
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
    return out, (C, S, dC, dS, aC, aS)
