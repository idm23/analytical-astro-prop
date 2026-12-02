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
import os
import sys
import urllib.request
import zipfile
from importlib import resources
from pathlib import Path

DATA_COMMIT = "fb5f0279320aacd8015780a7fda6f7f765a5ed4f"   # orekit-data, December 2026
_DATA_URL = ("https://gitlab.orekit.org/orekit/orekit-data/-/archive/{c}/"
             "orekit-data-{c}.zip")


def data_dir():
    """Where the data is (or will be)."""
    for var in ("ANALYTICAL_ASTRO_PROP_DATA", "OREKIT_DATA"):
        env = os.environ.get(var)
        if env:
            return Path(env)
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "analytical-astro-prop" / f"orekit-data-{DATA_COMMIT[:12]}"


def available():
    """Whether the data has been fetched."""
    return (data_dir() / "tai-utc.dat").exists()


def path(*parts):
    """A file of the data, with a hint to fetch it if it is missing."""
    p = data_dir().joinpath(*parts)
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run python -m analytical_astro_prop.data fetch")
    return p


def fetch(dest=None):
    """Download and unpack the data at :data:`DATA_COMMIT` into ``dest`` (default
    :func:`data_dir`), unless it is there already. Returns the directory."""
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


def iers_table(name):
    """The text of an IERS Conventions (2010) table shipped with the package, such as
    ``"tab5.2a"`` (the CIP's X), from https://iers-conventions.obspm.fr."""
    blob = resources.files("analytical_astro_prop").joinpath("iers2010", f"{name}.txt.gz")
    return gzip.decompress(blob.read_bytes()).decode("ascii")


def _main(argv):
    if argv[1:] == ["fetch"]:
        print(fetch())
        return 0
    print("usage: python -m analytical_astro_prop.data fetch", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
