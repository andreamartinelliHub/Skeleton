"""File formats: why they exist, how much they weigh, what zip does, RAM versus disk."""

import gzip
import io
import sqlite3
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# Why each format was born and where it is used today (sources: format specifications and common practice).
FORMATS = {
    "csv": dict(year=1972, why="scambiare tabelle tra programmi diversi, come testo semplice",
                human="sì", pros="lo apre qualunque programma", cons="pesante, perde i tipi (date, null)",
                uses="esportazioni, scambio con Excel, dati aperti"),
    "json": dict(year=2001, why="mandare dati strutturati tra browser e server",
                 human="sì", pros="annidato, universale sul web", cons="ripete i nomi dei campi su ogni riga",
                 uses="API web, configurazioni, log"),
    "xlsx": dict(year=2007, why="fogli di calcolo con formule e formattazione",
                 human="in Excel", pros="lo usano tutti in azienda", cons="lento, binario, limite di righe",
                 uses="report di gestione, contabilità, scambio con chi non programma"),
    "sqlite": dict(year=2000, why="un database relazionale in un solo file, senza server",
                   human="con un client", pros="query SQL, più tabelle collegate", cons="un solo scrittore alla volta",
                   uses="app mobili, browser, cache locali, prototipi"),
    "pickle": dict(year=1995, why="salvare oggetti Python così come sono",
                   human="no", pros="veloce, qualunque oggetto", cons="solo Python, insicuro da fonti esterne",
                   uses="cache private, modelli scikit-learn"),
    "parquet": dict(year=2013, why="analisi su grandi dati: a colonne e compresso",
                    human="no", pros="piccolo, veloce, tiene i tipi", cons="non si legge a mano",
                    uses="data lake, analisi, machine learning"),
    "feather": dict(year=2016, why="passare tabelle tra Python e R alla velocità della memoria",
                    human="no", pros="lettura e scrittura velocissime", cons="pesa più di parquet",
                    uses="cache tra script, scambio Python-R"),
}


def table(rows: int, seed: int = 0) -> pd.DataFrame:
    """A typical business table: an id, a date, a category, two numbers, a short text."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "id": np.arange(rows),
        "date": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365 * 24, rows), unit="h"),
        "category": rng.choice(["north", "south", "east", "west"], rows),
        "amount": rng.gamma(2.0, 50.0, rows).round(2),
        "quantity": rng.integers(1, 100, rows),
        "note": rng.choice(["ok", "late", "returned", "to check", ""], rows),
    })


def write(df: pd.DataFrame, fmt: str, target) -> None:
    """Write df as fmt to target: a path (disk) or a buffer (RAM)."""
    if fmt == "csv":
        df.to_csv(target, index=False)
    elif fmt == "json":
        df.to_json(target, orient="records", date_format="iso")
    elif fmt == "xlsx":
        df.to_excel(target, index=False)
    elif fmt == "pickle":
        df.to_pickle(target)
    elif fmt == "parquet":
        df.to_parquet(target, index=False)
    elif fmt == "feather":
        df.to_feather(target)
    elif fmt == "sqlite":
        con = sqlite3.connect(target)                  # ":memory:" is the RAM version
        df.to_sql("t", con, index=False, if_exists="replace")
        con.commit()
        return con
    else:
        raise ValueError(fmt)


def read(fmt: str, source):
    readers = {"csv": pd.read_csv, "json": lambda s: pd.read_json(s, orient="records"), "xlsx": pd.read_excel,
               "pickle": pd.read_pickle, "parquet": pd.read_parquet, "feather": pd.read_feather}
    if fmt == "sqlite":
        return pd.read_sql("SELECT * FROM t", source)
    return readers[fmt](source)


def _best(fn, repeat: int) -> float:
    """Shortest of `repeat` runs, in seconds: the least disturbed by the rest of the computer."""
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter(); fn(); times.append(time.perf_counter() - t0)
    return min(times)


def measure(df: pd.DataFrame, folder: Path, repeat: int = 3) -> pd.DataFrame:
    """For each format: size, size after gzip and zip, write and read time in RAM and on disk."""
    rows = []
    for fmt in FORMATS:
        path = folder / f"table.{fmt}"
        con = write(df, fmt, path)
        if con:
            con.close()
        raw = path.read_bytes()
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(path.name, raw)

        def ram_write():
            if fmt == "sqlite":
                write(df, fmt, ":memory:").close()
            else:
                write(df, fmt, io.StringIO() if fmt in ("csv", "json") else io.BytesIO())

        def ram_read():
            if fmt == "sqlite":
                con = write(df, fmt, ":memory:"); read(fmt, con); con.close()
            else:
                buf = io.StringIO(raw.decode()) if fmt in ("csv", "json") else io.BytesIO(raw)
                read(fmt, buf)

        def disk_write():
            if fmt == "sqlite":
                path.unlink(missing_ok=True)
                write(df, fmt, path).close()
            else:
                write(df, fmt, path)

        def disk_read():
            if fmt == "sqlite":
                con = sqlite3.connect(path); read(fmt, con); con.close()
            else:
                read(fmt, path)

        rows.append({
            "format": fmt, "size_mb": len(raw) / 1e6, "gzip_mb": len(gzip.compress(raw)) / 1e6,
            "zip_mb": z.getbuffer().nbytes / 1e6,
            "write_ram_s": _best(ram_write, repeat), "write_disk_s": _best(disk_write, repeat),
            "read_ram_s": _best(ram_read, repeat), "read_disk_s": _best(disk_read, repeat),
        })
    out = pd.DataFrame(rows).set_index("format")
    out["zip_saving"] = 1 - out.zip_mb / out.size_mb
    return out
