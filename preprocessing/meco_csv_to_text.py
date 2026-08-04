import pandas as pd
import argparse
import os
from pathlib import Path

def process_csv(file_path, output_dir, separator):
    """
    Reads a CSV file, groups by 'trialid', and writes the 'ia' column to text files.
    """
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return

    # Ensure required columns exist
    if 'trialid' not in df.columns or 'ia' not in df.columns:
        print(f"Skipping {file_path}: Missing 'trialid' or 'ia' columns.")
        return

    # Group by trialid
    grouped = df.groupby('trialid')

    for trial_id, group in grouped:
        # Sort by ianum just in case, though usually sequential
        if 'ianum' in group.columns:
            group = group.sort_values('ianum')
        
        # Extract words and join them
        words = group['ia'].astype(str).tolist()
        text_content = separator.join(words)

        # Define output filename
        output_filename = f"{trial_id}.txt"
        output_path = os.path.join(output_dir, output_filename)

        # Write to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text_content)

def main():
    parser = argparse.ArgumentParser(description="Convert MECO CSV files to text files based on trialid.")
    parser.add_argument('input_file', help='Path to a single input CSV file')
    parser.add_argument('--output_dir', default='output', help='Directory to save output text files')
    parser.add_argument('--separator', default=' ', help='Separator between words (default: whitespace)')

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print(f"Processing {args.input_file}...")
    process_csv(args.input_file, args.output_dir, args.separator)

    print("Done.")

if __name__ == "__main__":
    main()