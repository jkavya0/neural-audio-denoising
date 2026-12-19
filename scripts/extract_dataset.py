"""Extracts VoiceBank+DEMAND (16 kHz) from the Hugging Face parquet files into WAV pairs.

Download first:
    pip install huggingface_hub
    hf download JacobLinCool/VoiceBank-DEMAND-16k --repo-type dataset --local-dir data/parquet

Then:
    python scripts/extract_dataset.py --parquet data/parquet/data --out data/voicebank

Result: data/voicebank/{train,test}/{clean,noisy}/<id>.wav
"""

import argparse
import io
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf


def extract_split(name, files, out_root: Path) -> int:
    clean_dir = out_root / name / "clean"
    noisy_dir = out_root / name / "noisy"
    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for f in files:
        print(f"{name}: {f.name}")
        # Read row groups one at a time so a whole parquet file never has to fit in memory.
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            for rec in pf.read_row_group(g).to_pylist():
                clean, sr_c = sf.read(io.BytesIO(rec["clean"]["bytes"]), dtype="float32")
                noisy, sr_n = sf.read(io.BytesIO(rec["noisy"]["bytes"]), dtype="float32")
                if sr_c != 16000 or sr_n != 16000 or clean.shape != noisy.shape:
                    raise ValueError(f"unexpected format for {rec['id']}")
                sf.write(clean_dir / f"{rec['id']}.wav", clean, 16000, subtype="FLOAT")
                sf.write(noisy_dir / f"{rec['id']}.wav", noisy, 16000, subtype="FLOAT")
                count += 1
    print(f"{name}: {count} pairs")
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet/data"))
    ap.add_argument("--out", type=Path, default=Path("data/voicebank"))
    args = ap.parse_args()

    for split in ("train", "test"):
        files = sorted(args.parquet.glob(f"{split}-*.parquet"))
        if not files:
            raise SystemExit(f"no {split}-*.parquet files in {args.parquet}")
        extract_split(split, files, args.out)


if __name__ == "__main__":
    main()
