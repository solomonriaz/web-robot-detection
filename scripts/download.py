"""Fetch the labelled sessions from "Web robot detection - Server logs"
(Lagopoulos & Tsoumakas, Zenodo 3477932, CC BY 4.0) into data/.
Only the 16 MB feature file; the 3.2 GB raw log is not needed."""

import pathlib
import urllib.request

URL = "https://zenodo.org/api/records/3477932/files/simple_features.csv/content"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "simple_features.csv"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        print(f"already have {OUT}")
        return
    print(f"downloading {URL}")
    # Download beside OUT and rename, so a broken download is never taken for the data.
    part = OUT.with_name(OUT.name + ".part")
    urllib.request.urlretrieve(URL, part)
    part.replace(OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
