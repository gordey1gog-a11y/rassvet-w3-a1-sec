"""Materialize exchange-signed monthly funding archives on an ephemeral runner."""
import argparse
import hashlib
import urllib.request
from pathlib import Path
from bars import bounds

def run(root,coin,month):
    bounds(month)
    name=f"{coin}-fundingRate-{month}.zip"
    target=root/"market_all/fundingRate"/coin/name
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        return
    url=f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{coin}/{name}"
    with urllib.request.urlopen(url+".CHECKSUM",timeout=60) as f:
        checksum=f.read(1024).decode().split()[0].lower()
    urllib.request.urlretrieve(url,target)
    with target.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=checksum:
            raise ValueError(f"Funding checksum mismatch {name}")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("coin")
    p.add_argument("month")
    a=p.parse_args()
    run(a.root,a.coin,a.month)

