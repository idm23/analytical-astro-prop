"""Gravity files as they are distributed: plain, gzip, bzip2 or Unix-compress (``.Z``)."""

import bz2
import gzip
from pathlib import Path


def open_bytes(source: str | Path | bytes) -> bytes:
    """The decompressed bytes of a file, whose compression its first bytes tell.

    Parameters
    ----------
    source : str | Path | bytes
        A path, or the bytes themselves.

    Returns
    -------
    bytes
        The content.
    """
    raw = Path(source).read_bytes() if not isinstance(source, (bytes, bytearray)) else bytes(source)
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw)
    if raw[:2] == b"\x1f\x9d":
        return unix_decompress(raw)
    if raw[:3] == b"BZh":
        return bz2.decompress(raw)
    return raw


def unix_decompress(raw: bytes) -> bytes:
    """Decompress Unix ``compress`` (``.Z``, LZW) data.

    Parameters
    ----------
    raw : bytes
        The compressed data.

    Returns
    -------
    bytes
        The decompressed data.

    Raises
    ------
    ValueError
        If the data is not in this format or is corrupt.
    """
    if raw[:2] != b"\x1f\x9d":
        raise ValueError("not Unix-compressed data")
    flags = raw[2]
    max_bits, block = flags & 0x1F, bool(flags & 0x80)
    out = bytearray()
    table = [bytes([i]) for i in range(256)]
    if block:
        table.append(b"")                       # 256: CLEAR
    bits, prev = 9, None
    data_bits = raw[3:]
    pos, nbits_total = 0, len(data_bits) * 8
    group_start = 0
    while True:
        # codes are read in groups of 8 of the current width; a width change or a
        # CLEAR skips to the end of the group.
        if pos + bits > nbits_total:
            break
        byte, off = divmod(pos, 8)
        chunk = int.from_bytes(data_bits[byte:byte + 4].ljust(4, b"\0"), "little")
        code = (chunk >> off) & ((1 << bits) - 1)
        pos += bits
        if block and code == 256:
            group = bits * 8
            pos = group_start + ((pos - group_start + group - 1) // group) * group
            group_start = pos
            table = table[:257]
            bits, prev = 9, None
            continue
        if prev is None:
            entry = table[code]
        elif code < len(table):
            entry = table[code]
            table.append(prev + entry[:1])
        elif code == len(table):
            entry = prev + prev[:1]
            table.append(entry)
        else:
            raise ValueError("corrupt Unix-compressed data")
        out += entry
        prev = entry
        if len(table) >= (1 << bits) and bits < max_bits:
            group = bits * 8
            pos = group_start + ((pos - group_start + group - 1) // group) * group
            group_start = pos
            bits += 1
    return bytes(out)
