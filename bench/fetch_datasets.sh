#!/bin/sh
# Downloads the benchmark volumes from the Open SciVis Datasets
# (https://klacansky.com/open-scivis-datasets/, ~800 MB) into the given
# folder, and checks them against the collection's SHA-512 sums.
set -eu
dir=${1:?usage: fetch_datasets.sh <folder>}
base=http://klacansky.com/open-scivis-datasets
mkdir -p "$dir"
cd "$dir"
curl -sSL -o datasets.json "$base/datasets.json"
for f in bonsai/bonsai_256x256x256_uint8.raw \
         stent/stent_512x512x174_uint16.raw \
         duct/duct_193x194x1000_float32.raw \
         magnetic_reconnection/magnetic_reconnection_512x512x512_float32.raw; do
  [ -f "$(basename "$f")" ] || curl -sSL --retry 3 -o "$(basename "$f")" "$base/$f"
done
python3 - <<'EOF'
import hashlib, json
index = json.load(open("datasets.json"))
for name in ["bonsai", "stent", "duct", "magnetic_reconnection"]:
    fname = index[name]["url"].split("/")[-1]
    ok = hashlib.sha512(open(fname, "rb").read()).hexdigest() == index[name]["sha512sum"]
    print(f"{fname}: {'OK' if ok else 'CHECKSUM MISMATCH'}")
EOF
