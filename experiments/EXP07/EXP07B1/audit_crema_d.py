"""
Audit script for Workstream B: CREMA-D Forensic Validation.
Inspects file counts, backup integrity, manifest mapping, and hash reproducibility.
"""

import os
import glob
import json
import csv
import hashlib

AUDIO_DIR = "datasets/raw/crema_d/AudioWAV"
BACKUP_DIR = "datasets/raw/crema_d/AudioWAV_lfs_stubs_backup"
INTEGRITY_CSV = "experiments/EXP07/EXP07B/file_integrity.csv"
METADATA_CSV = "experiments/EXP07/EXP07B/audio_metadata.csv"
MANIFEST_JSON = "experiments/EXP07/EXP07B/acquisition_manifest.json"
SENTENCES_CSV = "datasets/raw/crema_d/SentenceFilenames.csv"

def audit_crema_d():
    print("=== Workstream B: CREMA-D Forensic Audit ===")
    
    # 1. File counts
    actual_wavs = glob.glob(os.path.join(AUDIO_DIR, "*.wav"))
    backup_stubs = glob.glob(os.path.join(BACKUP_DIR, "*.wav"))
    print(f"Active WAV files: {len(actual_wavs)}")
    print(f"Backup LFS stub files: {len(backup_stubs)}")
    
    actual_basenames = set(os.path.basename(f) for f in actual_wavs)
    backup_basenames = set(os.path.basename(f) for f in backup_stubs)
    
    # Check uniqueness
    print(f"Unique active filenames: {len(actual_basenames)}")
    print(f"Unique backup filenames: {len(backup_basenames)}")
    
    # Check set difference
    diff_act_back = actual_basenames - backup_basenames
    diff_back_act = backup_basenames - actual_basenames
    print(f"In active but not backup: {diff_act_back}")
    print(f"In backup but not active: {diff_back_act}")
    
    # Check for LFS pointer stubs remaining in active directory
    sample_stubs_in_active = 0
    for fpath in actual_wavs[:500]:  # check first 500 files
        with open(fpath, "rb") as f:
            header = f.read(100)
            if b"version https://git-lfs.github.com" in header:
                sample_stubs_in_active += 1
    print(f"LFS stubs found in active audio sample (500 checked): {sample_stubs_in_active}")
    
    # Check backup files are genuine LFS stubs
    backup_genuine_stubs = 0
    for fpath in backup_stubs[:500]:
        with open(fpath, "rb") as f:
            header = f.read(100)
            if b"version https://git-lfs.github.com" in header:
                backup_genuine_stubs += 1
    print(f"Genuine LFS stubs in backup sample (500 checked): {backup_genuine_stubs}/500")
    
    # 2. Check SentenceFilenames.csv
    sentence_names = set()
    with open(SENTENCES_CSV, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if len(row) >= 2:
                sentence_names.add(row[1].strip() + ".wav")
    print(f"SentenceFilenames entries: {len(sentence_names)}")
    diff_sent_act = sentence_names - actual_basenames
    diff_act_sent = actual_basenames - sentence_names
    print(f"In SentenceFilenames but not active: {diff_sent_act}")
    print(f"In active but not SentenceFilenames: {diff_act_sent}")
    
    # 3. Check Manifest and Integrity CSV
    with open(MANIFEST_JSON, "r") as f:
        manifest = json.load(f)
    print(f"Manifest total files recorded: {manifest.get('total_files')}")
    
    integrity_rows = []
    with open(INTEGRITY_CSV, "r") as f:
        reader = csv.DictReader(f)
        integrity_rows = list(reader)
    print(f"Integrity CSV total rows: {len(integrity_rows)}")
    
    metadata_rows = []
    with open(METADATA_CSV, "r") as f:
        reader = csv.DictReader(f)
        metadata_rows = list(reader)
    print(f"Metadata CSV total rows: {len(metadata_rows)}")
    
    # Check hash matching logic in integrity CSV
    hash_matches = sum(1 for r in integrity_rows if r["sha256_match"].lower() == "true")
    print(f"Integrity CSV reported sha256 matches: {hash_matches}/{len(integrity_rows)}")
    
    # 4. Independent hash validation on a deterministically sampled 50 files
    # Compare active file SHA256 against backup LFS stub OID
    import random
    random.seed(42)
    sample_files = random.sample(actual_wavs, 50)
    independent_matches = 0
    for fpath in sample_files:
        bname = os.path.basename(fpath)
        with open(fpath, "rb") as f:
            computed_sha = hashlib.sha256(f.read()).hexdigest()
        
        # Read reference from backup stub
        stub_path = os.path.join(BACKUP_DIR, bname)
        ref_oid = None
        with open(stub_path, "r", errors="ignore") as f:
            for line in f:
                if line.startswith("oid sha256:"):
                    ref_oid = line.split(":")[1].strip()
        if computed_sha == ref_oid:
            independent_matches += 1
        else:
            print(f"Mismatch in sample: {bname} - computed={computed_sha}, ref={ref_oid}")
    print(f"Independent sample hash verification (50 random files): {independent_matches}/50 matches")

if __name__ == "__main__":
    audit_crema_d()
