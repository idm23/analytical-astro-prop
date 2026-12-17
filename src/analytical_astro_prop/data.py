"""Data files: leap seconds, Earth orientation, ephemerides, gravity fields, space weather.

The package reads the files of the ``orekit-data`` repository: they are the usual
public sources (IERS, JPL, ICGEM, CSSI) in one layout, and the same files Orekit
reads, so a comparison with Orekit tests the models and not the data. They are
fetched at the commit :data:`DATA_COMMIT`, so that results are reproducible (the
Earth orientation and space weather files are updated monthly)::

    python -m analytical_astro_prop.data fetch        # about 40 MB

into ``$ANALYTICAL_ASTRO_PROP_DATA`` (or ``$OREKIT_DATA``) if set, else the user
cache. The IERS Conventions (2010) tables this package needs ship with it
(:func:`iers_table`).
"""

import gzip
import io
import logging
import os
import sys
import urllib.request
import zipfile
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

logger = logging.getLogger(__name__)

DATA_COMMIT = "fb5f0279320aacd8015780a7fda6f7f765a5ed4f"   # orekit-data, December 2026
_DATA_URL = ("https://gitlab.orekit.org/orekit/orekit-data/-/archive/{c}/"
             "orekit-data-{c}.zip")


def data_dir() -> Path:
    """Where the data is (or will be).

    Returns
    -------
    Path
        The directory, which may not exist yet.
    """
    for var in ("ANALYTICAL_ASTRO_PROP_DATA", "OREKIT_DATA"):
        env = os.environ.get(var)
        if env:
            return Path(env)
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "analytical-astro-prop" / f"orekit-data-{DATA_COMMIT[:12]}"


def available() -> bool:
    """Whether the data has been fetched.

    Returns
    -------
    bool
        True if the data is in :func:`data_dir`.
    """
    return (data_dir() / "tai-utc.dat").exists()


def path(*parts: str) -> Path:
    """A file of the data, with a hint to fetch it if it is missing.

    Parameters
    ----------
    *parts : str
        Path components below :func:`data_dir`.

    Returns
    -------
    Path
        The file's path.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    """
    p = data_dir().joinpath(*parts)
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run python -m analytical_astro_prop.data fetch")
    return p


def fetch(dest: str | Path | None = None) -> Path:
    """Download and unpack the data at :data:`DATA_COMMIT` into ``dest`` (default
    :func:`data_dir`), unless it is there already. Returns the directory.

    Parameters
    ----------
    dest : str | Path | None, default None
        Where to unpack.

    Returns
    -------
    Path
        The directory.
    """
    dest = Path(dest) if dest is not None else data_dir()
    if (dest / "tai-utc.dat").exists():
        return dest
    with urllib.request.urlopen(_DATA_URL.format(c=DATA_COMMIT), timeout=600) as r:
        blob = r.read()
    tmp = dest.with_name(dest.name + ".partial")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for info in z.infolist():
            name = info.filename.split("/", 1)[1] if "/" in info.filename else ""
            if not name or info.is_dir():
                continue
            out = tmp / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(info))
    if not (tmp / "tai-utc.dat").exists():
        raise RuntimeError("the orekit-data archive has no tai-utc.dat")
    tmp.rename(dest)
    return dest


def iers_table(name: str) -> str:
    """The text of an IERS Conventions (2010) table shipped with the package, such as
    ``"tab5.2a"`` (the CIP's X), from https://iers-conventions.obspm.fr.

    Parameters
    ----------
    name : str
        The table's name.

    Returns
    -------
    str
        The table's text.
    """
    blob = resources.files("analytical_astro_prop").joinpath("iers2010", f"{name}.txt.gz")
    return gzip.decompress(blob.read_bytes()).decode("ascii")


def _main(argv: Sequence[str]) -> int:
    if list(argv[1:]) == ["fetch"]:
        logger.info("%s", fetch())
        return 0
    logger.error("usage: python -m analytical_astro_prop.data fetch")
    return 2


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(_main(sys.argv))
