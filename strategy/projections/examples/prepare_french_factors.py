"""Convert Kenneth French's daily 3-factor file (zip, percent, YYYYMMDD) into the package's
factor CSV format.
"""
import io
import sys
import zipfile

import pandas as pd


def convert(zip_path: str, out: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(",Mkt-RF"))
    body = []
    for l in lines[start + 1:]:
        if not l.strip() or not l.strip()[0].isdigit():
            break
        body.append(l)
    df = pd.read_csv(io.StringIO("\n".join([lines[start]] + body)))
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    d = convert(sys.argv[1], sys.argv[2])
    print(d.shape, d.date.min().date(), d.date.max().date())
