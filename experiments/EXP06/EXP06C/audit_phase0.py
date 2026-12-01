import os
import glob
import json
from pathlib import Path

print("=== 1. MODELS DIRECTORY ===")
for p in sorted(Path("models").glob("**/*")):
    if p.is_file():
        print(f"{p} ({p.stat().st_size} bytes)")

print("\n=== 2. EXPERIMENTS DIRECTORY ===")
for p in sorted(Path("experiments").glob("*")):
    if p.is_dir():
        print(f"Directory: {p.name}")
        for child in sorted(p.glob("*")):
            if child.is_file():
                print(f"  {child.name} ({child.stat().st_size} bytes)")

print("\n=== 3. DATASETS DIRECTORY ===")
for p in sorted(Path("datasets").glob("**/*")):
    if p.is_file() and not p.suffix == ".wav":
        print(f"{p} ({p.stat().st_size} bytes)")

print("\n=== 4. AUDIO SEARCH (LONG / NARRATION) ===")
for p in sorted(Path(".").glob("**/*.wav")):
    size = p.stat().st_size
    name = p.name.lower()
    # Looking for math or narration or large file
    if size >= 1000000 or "math" in name or "narrat" in name:
        print(f"Match: {p} ({size / (1024*1024):.2f} MB)")

print("\n=== 5. DEMO SAMPLES ===")
for p in sorted(Path("demo_samples").glob("*")):
    print(f"{p} ({p.stat().st_size} bytes)")
