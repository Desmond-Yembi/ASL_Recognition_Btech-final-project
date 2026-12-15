"""
BSL Recognition - Kaggle Dataset Extractor
===========================================
Author      : [Your Name]
Project     : Real-time BSL Recognition & Translation
Description : Extracts 1000 images (index 1500:2500) from each
              letter folder in the Kaggle dataset and saves them
              into one organised main folder.

Input structure:
    data/kaggle_dataset/
        ├── A/  (3000 images)
        ├── B/  (3000 images)
        └── ... (up to Z)

Output structure:
    data/kaggle_extracted/
        ├── A/  (1000 images — index 1500 to 2499)
        ├── B/  (1000 images — index 1500 to 2499)
        └── ... (up to Z)
"""

import os
import glob
import shutil


# ─────────────────────────────────────────────
#  CONFIGURATION — edit these paths
# ─────────────────────────────────────────────

IMAGE_PATH  = os.path.join('', 'asl_alphabet')   # your original dataset
OUTPUT_PATH    = os.path.join('..', 'asl_extracted')  # new folder for extracted images

ASL_ALPHABET   = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')

# Slice range — extract images at index 1500 up to (not including) 2500
START_INDEX    = 1500
END_INDEX      = 2500   # 2500 - 1500 = 1000 images

# Supported image formats
IMG_EXTENSIONS = ['*.jpg', '*.jpeg', '*.png', '*.bmp',
                  '*.JPG', '*.JPEG', '*.PNG']


# ─────────────────────────────────────────────
#  FUNCTION 1 — Find All Images for a Letter
# ─────────────────────────────────────────────

def find_images(letter):
    """
    Find all image files in the Kaggle folder for a given letter.
    Tries uppercase (A/) then lowercase (a/) folder name.
    Returns a sorted list so slicing is consistent every run.

    Args:
        letter (str): e.g. 'A'

    Returns:
        list of str: sorted file paths
    """
    folder = os.path.join(IMAGE_PATH, letter)
    if not os.path.exists(folder):
        folder = os.path.join(IMAGE_PATH, letter.lower())
    if not os.path.exists(folder):
        return []

    images = []
    for ext in IMG_EXTENSIONS:
        images.extend(glob.glob(os.path.join(folder, ext)))

    return sorted(images)   # sorted so index 1500:2500 is consistent


# ─────────────────────────────────────────────
#  FUNCTION 2 — Extract Images for One Letter
# ─────────────────────────────────────────────

def extract_letter(letter):
    """
    Extract images [START_INDEX:END_INDEX] from one letter folder
    and copy them into OUTPUT_PATH/<letter>/.

    Args:
        letter (str): Letter to process e.g. 'A'

    Returns:
        dict: {
            'letter'   : str,
            'total'    : int,  total images found in source folder
            'extracted': int,  images successfully copied
            'skipped'  : int   images not available in range
        }
    """
    all_images = find_images(letter)
    total      = len(all_images)

    # ── Check if enough images exist for the requested range
    if total < START_INDEX:
        print(f"  [{letter}] ⚠  Only {total} images found — "
              f"none in range [{START_INDEX}:{END_INDEX}]. Skipping.")
        return {'letter': letter, 'total': total,
                'extracted': 0, 'skipped': total}

    # ── Slice the requested range
    # If fewer than END_INDEX images exist, take what's available from START_INDEX
    selected = all_images[START_INDEX:END_INDEX]
    available = len(selected)

    if available < (END_INDEX - START_INDEX):
        print(f"  [{letter}] ⚠  Only {available} images available "
              f"in range [{START_INDEX}:{END_INDEX}] "
              f"(dataset has {total} total). Using {available}.")

    # ── Create output folder for this letter
    out_folder = os.path.join(OUTPUT_PATH, letter)
    os.makedirs(out_folder, exist_ok=True)

    # ── Copy each selected image to output folder
    extracted = 0
    for img_path in selected:
        filename     = os.path.basename(img_path)
        dest_path    = os.path.join(out_folder, filename)

        # If filename already exists, prefix with original index to avoid overwrite
        if os.path.exists(dest_path):
            name, ext = os.path.splitext(filename)
            dest_path = os.path.join(out_folder, f"{name}_{extracted}{ext}")

        shutil.copy2(img_path, dest_path)
        extracted += 1

    return {
        'letter'   : letter,
        'total'    : total,
        'extracted': extracted,
        'skipped'  : total - extracted
    }


# ─────────────────────────────────────────────
#  FUNCTION 3 — Verify Output
# ─────────────────────────────────────────────

def verify_output():
    """
    Check the output folder and confirm image counts per letter.

    Returns:
        dict: {letter: image_count} for all letters found
    """
    results = {}

    for letter in ASL_ALPHABET:
        out_folder = os.path.join(OUTPUT_PATH, letter)
        if not os.path.exists(out_folder):
            results[letter] = 0
            continue

        images = []
        for ext in IMG_EXTENSIONS:
            images.extend(glob.glob(os.path.join(out_folder, ext)))
        results[letter] = len(images)

    return results


# ─────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("   KAGGLE DATASET EXTRACTOR")
    print("=" * 60)
    print(f"  Source     : {IMAGE_PATH}/")
    print(f"  Output     : {OUTPUT_PATH}/")
    print(f"  Slice      : [{START_INDEX}:{END_INDEX}]")
    print(f"  Per letter : {END_INDEX - START_INDEX} images")
    print(f"  Letters    : {len(ASL_ALPHABET)}")
    print(f"  Max total  : {len(ASL_ALPHABET) * (END_INDEX - START_INDEX)} images")
    print("=" * 60)

    # ── Validate source path
    if not os.path.exists(IMAGE_PATH):
        print(f"\n❌ Source folder not found: {IMAGE_PATH}")
        print("   Check your KAGGLE_PATH setting at the top of the script.")
        return

    # ── Create main output folder
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    print(f"\nOutput folder ready: {OUTPUT_PATH}/\n")

    # ── Extract images for all 26 letters
    all_results = []

    for idx, letter in enumerate(ASL_ALPHABET):
        print(f"[{idx+1:02d}/26]  Extracting letter: {letter} ... ", end='')
        result = extract_letter(letter)
        all_results.append(result)
        print(f"✓  {result['extracted']} images copied  "
              f"(source had {result['total']} total)")

    # ── Verify output
    print("\nVerifying output...")
    verification = verify_output()

    # ── Final report
    total_extracted = sum(r['extracted'] for r in all_results)
    failed_letters  = [r['letter'] for r in all_results if r['extracted'] == 0]

    print("\n" + "=" * 60)
    print("   EXTRACTION COMPLETE")
    print("=" * 60)
    print(f"  Total images extracted : {total_extracted}")
    print(f"  Output location        : {OUTPUT_PATH}/")
    print()
    print(f"  {'Letter':<8} {'Extracted':>10} {'Verified':>10}")
    print(f"  {'-'*30}")

    for letter in ASL_ALPHABET:
        extracted = next(r['extracted'] for r in all_results if r['letter'] == letter)
        verified  = verification.get(letter, 0)
        match     = '✓' if extracted == verified else '✗'
        print(f"  {match}  {letter:<6} {extracted:>10} {verified:>10}")

    print("=" * 60)

    if failed_letters:
        print(f"\n⚠️  No images extracted for: {', '.join(failed_letters)}")
        print("   These letters may have fewer than 1500 images in the source.")
    else:
        print(f"\n✅ All 26 letters extracted successfully!")
        print(f"   Use  '{OUTPUT_PATH}'  as your KAGGLE_PATH in the processing notebook.")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == '__main__':
    main()
