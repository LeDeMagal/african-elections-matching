"""
Apply Manual Review Decisions to V4 Name Matching Results
=========================================================
Reads the manual review CSV files and updates candidate ID assignments
based on user decisions (same_person column: 1=match, 0=not match).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Set, Tuple
import logging

# Setup
PROJECT_ROOT = Path(r"C:\Users\eclmdm\Dropbox\Elections Africa")
V4_OUTPUT_DIR = PROJECT_ROOT / "Output" / "name_matching_v4"
REVIEW_DIR = PROJECT_ROOT / "Output" / "manual_review"
FINAL_OUTPUT_DIR = PROJECT_ROOT / "Output" / "name_matching_final"

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')
logger = logging.getLogger(__name__)

class UnionFind:
    """Union-Find data structure for managing candidate groupings."""
    def __init__(self):
        self.parent = {}
        self.rank = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1

    def get_groups(self) -> Dict[str, Set[str]]:
        """Return dict mapping root -> set of all members."""
        groups = {}
        for x in self.parent:
            root = self.find(x)
            if root not in groups:
                groups[root] = set()
            groups[root].add(x)
        return groups


def load_review_decisions(country: str) -> pd.DataFrame:
    """Load manual review decisions for a country."""
    review_file = REVIEW_DIR / f"{country}_v4_review.csv"
    if not review_file.exists():
        return pd.DataFrame()

    df = pd.read_csv(review_file)
    return df


def load_matches_log(country: str) -> pd.DataFrame:
    """Load the matches log containing all accept/review decisions."""
    log_file = V4_OUTPUT_DIR / f"{country}_matches_log_v4.csv"
    if not log_file.exists():
        return pd.DataFrame()

    df = pd.read_csv(log_file)
    return df


def apply_decisions(country: str) -> Tuple[int, int, int]:
    """
    Apply review decisions for a country.
    Returns: (n_confirmed, n_rejected, n_unchanged)
    """
    # Load the matched data
    matched_file = V4_OUTPUT_DIR / f"{country}_matched_v4.dta"
    if not matched_file.exists():
        logger.warning(f"No matched file for {country}")
        return 0, 0, 0

    df = pd.read_stata(matched_file)

    # Load matches log (all auto-accepted matches)
    matches_log = load_matches_log(country)

    # Load manual review decisions
    review_df = load_review_decisions(country)

    if review_df.empty and matches_log.empty:
        logger.info(f"{country}: No matches to process")
        # Just copy the file as-is
        save_final_output(df, country)
        return 0, 0, len(df)

    # Build Union-Find from auto-accepted matches
    uf = UnionFind()

    # Create a key for each observation: (year, district_clean, candidate_clean)
    df['obs_key'] = df.apply(lambda r: (int(r['year']), str(r.get('district_clean', r.get('district', ''))).upper(),
                                         str(r.get('candidate_clean', r.get('candidate', ''))).upper()), axis=1)

    # Process auto-accepted matches from log
    n_auto_accepted = 0
    if not matches_log.empty:
        for _, row in matches_log.iterrows():
            if row.get('decision') == 'accept':
                # Find the observations that match
                key1 = (int(row['year1']), str(row['district1']).upper(), str(row['candidate1']).upper())
                key2 = (int(row['year2']), str(row['district2']).upper(), str(row['candidate2']).upper())
                uf.union(str(key1), str(key2))
                n_auto_accepted += 1

    # Process manual review decisions
    n_confirmed = 0
    n_rejected = 0

    if not review_df.empty:
        for _, row in review_df.iterrows():
            same_person = row.get('same_person')

            # Skip if not reviewed (NaN or empty)
            if pd.isna(same_person):
                continue

            key1 = (int(row['year1']), str(row['district1']).upper(), str(row['candidate1']).upper())
            key2 = (int(row['year2']), str(row['district2']).upper(), str(row['candidate2']).upper())

            if int(same_person) == 1:
                # Confirmed match - union the candidates
                uf.union(str(key1), str(key2))
                n_confirmed += 1
            else:
                # Rejected match - do NOT union (they stay separate)
                n_rejected += 1

    # Assign new candidate IDs based on final groupings
    groups = uf.get_groups()

    # Create mapping from obs_key to candidate ID
    key_to_cid = {}
    cid_counter = 1

    # First, assign IDs to grouped candidates
    for root, members in groups.items():
        for member in members:
            key_to_cid[member] = cid_counter
        cid_counter += 1

    # Assign IDs to ungrouped candidates
    for key in df['obs_key'].apply(str).unique():
        if key not in key_to_cid:
            key_to_cid[key] = cid_counter
            cid_counter += 1

    # Apply new IDs
    # Country code prefix (first 2 letters + number)
    country_code = country[:3].upper()
    df['cID_final'] = df['obs_key'].apply(lambda k: f"{country_code}_{key_to_cid.get(str(k), 0):06d}")

    # Count candidates appearing multiple times
    cid_counts = df['cID_final'].value_counts()
    n_repeat = (cid_counts > 1).sum()
    max_appearances = cid_counts.max() if len(cid_counts) > 0 else 0

    logger.info(f"{country}: {n_auto_accepted} auto-accepted, {n_confirmed} confirmed, {n_rejected} rejected")
    logger.info(f"{country}: {n_repeat} candidates appear 2+ times, max {max_appearances} appearances")

    # Save final output
    save_final_output(df, country)

    return n_confirmed, n_rejected, n_auto_accepted


def save_final_output(df: pd.DataFrame, country: str):
    """Save the final matched data with corrected candidate IDs."""
    FINAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Drop the temporary obs_key column if it exists
    if 'obs_key' in df.columns:
        df = df.drop(columns=['obs_key'])

    # Save as CSV and DTA
    csv_path = FINAL_OUTPUT_DIR / f"{country}_final.csv"
    dta_path = FINAL_OUTPUT_DIR / f"{country}_final.dta"

    df.to_csv(csv_path, index=False)

    # For Stata, need to handle string lengths
    df_stata = df.copy()
    for col in df_stata.select_dtypes(include=['object']).columns:
        df_stata[col] = df_stata[col].astype(str).str[:244]  # Stata string limit

    df_stata.to_stata(dta_path, write_index=False, version=118)

    logger.info(f"Saved: {csv_path.name}")


def main():
    """Process all countries with review files."""
    FINAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Get all countries that have matched V4 files
    matched_files = list(V4_OUTPUT_DIR.glob("*_matched_v4.dta"))
    countries = [f.stem.replace("_matched_v4", "") for f in matched_files]

    logger.info(f"Processing {len(countries)} countries...")

    total_confirmed = 0
    total_rejected = 0
    total_auto = 0

    results = []

    for country in sorted(countries):
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {country}")
        logger.info('='*60)

        try:
            confirmed, rejected, auto = apply_decisions(country)
            total_confirmed += confirmed
            total_rejected += rejected
            total_auto += auto

            results.append({
                'country': country,
                'auto_accepted': auto,
                'confirmed': confirmed,
                'rejected': rejected,
                'status': 'success'
            })
        except Exception as e:
            logger.error(f"Error processing {country}: {e}")
            results.append({
                'country': country,
                'auto_accepted': 0,
                'confirmed': 0,
                'rejected': 0,
                'status': f'error: {e}'
            })

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("SUMMARY")
    logger.info('='*60)
    logger.info(f"Countries processed: {len(countries)}")
    logger.info(f"Auto-accepted matches: {total_auto}")
    logger.info(f"Manually confirmed: {total_confirmed}")
    logger.info(f"Manually rejected: {total_rejected}")
    logger.info(f"Output directory: {FINAL_OUTPUT_DIR}")

    # Save results summary
    results_df = pd.DataFrame(results)
    results_df.to_csv(FINAL_OUTPUT_DIR / "processing_summary.csv", index=False)
    logger.info(f"Summary saved to: processing_summary.csv")


if __name__ == '__main__':
    main()
