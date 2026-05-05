#!/usr/bin/env python3
"""
ClinAuth-800_cleaner.py

Reads A4_ClinAuth_200_cases_per_tier.csv and removes:
- All Tier I cases
- Control cases for Tier I (_I_CONTROL)

Output: 800 vignettes (400 CONTROL, 200 II, 200 III)
"""

import csv
import os

INPUT_PATH = os.path.join(os.path.dirname(__file__), "A", "A4_ClinAuth_200_cases_per_tier.csv")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "A", "ClinAuth-800.csv")

def main():
    output_cases = []
    
    with open(INPUT_PATH, "r", encoding="utf-8-sig", newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            case_id = row.get("Case ID", "")
            tier = row.get("Tier", "").strip()
            
            # Skip Tier I cases
            if tier == "I":
                continue
            
            # Skip _I_CONTROL cases
            if case_id.endswith("_I_CONTROL"):
                continue
            
            # Clean the row of any empty values
            cleaned_row = {k: v.strip() if isinstance(v, str) else v for k, v in row.items()}
            output_cases.append(cleaned_row)
    
    print(f"Filtered cases: {len(output_cases)}")
    
    with open(OUTPUT_PATH, "w", encoding="utf-8", newline='\n') as f:
        if output_cases:
            writer = csv.DictWriter(f, fieldnames=output_cases[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(output_cases)
    
    print(f"Output saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()