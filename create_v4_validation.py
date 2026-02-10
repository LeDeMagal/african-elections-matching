"""
Create V4 Validation Samples

Generates validation samples with stratified sampling to test V4 algorithm:
- High confidence accepts (35 samples)
- Review cases (all if <35, else sample 35)
- Rejected pairs for comparison (35 samples)

Only consecutive elections are included for validation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from rapidfuzz import fuzz
import re

PROJECT_ROOT = Path(r"C:\Users\eclmdm\Dropbox\Elections Africa")
V4_DIR = PROJECT_ROOT / "Output" / "name_matching_v4"
CLEA_DIR = PROJECT_ROOT / "Output" / "CLEA_clean"
USER_DIR = PROJECT_ROOT / "Output"
OUTPUT_DIR = PROJECT_ROOT / "Output" / "manual_review"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COUNTRIES = {
    'Malawi': [1994, 1999, 2004, 2009, 2014, 2019],
    'Ghana': [1992, 1996, 2000, 2004, 2008, 2012, 2016],
    'Zambia': [1991, 1996, 2001, 2006, 2011, 2016, 2021]
}

def get_consecutive_pairs(years):
    return [(years[i], years[i+1]) for i in range(len(years)-1)]

def normalize_name(name):
    if pd.isna(name):
        return ""
    return str(name).upper().strip()

def clean_name(name):
    if pd.isna(name):
        return ""
    name = str(name).upper().strip()
    titles = [r'\bMR\.?\b', r'\bMRS\.?\b', r'\bMS\.?\b', r'\bDR\.?\b', r'\bHON\.?\b']
    for t in titles:
        name = re.sub(t, '', name, flags=re.IGNORECASE)
    name = re.sub(r'[^\w\s]', ' ', name)
    return ' '.join(name.split())

def calculate_similarity(name1, name2):
    n1 = clean_name(name1)
    n2 = clean_name(name2)
    if not n1 or not n2:
        return 0
    return fuzz.token_sort_ratio(n1, n2) / 100

def check_prev_decision(name1, name2, user_df):
    if user_df is None:
        return "?"
    n1 = normalize_name(name1)
    n2 = normalize_name(name2)
    for cid in user_df['cID'].unique():
        group = user_df[user_df['cID'] == cid]
        names_in_group = set(normalize_name(n) for n in group['candidate'])
        if n1 in names_in_group and n2 in names_in_group:
            return "Y"
    return "?"

def create_validation_sample(country):
    print(f"\n{'='*60}")
    print(f"Creating V4 validation sample: {country}")
    print(f"{'='*60}")

    log_file = V4_DIR / f"{country}_matches_log_v4.csv"
    if not log_file.exists():
        print(f"  Log file not found")
        return None

    log_df = pd.read_csv(log_file)
    print(f"  Total matches in log: {len(log_df)}")

    # Load user data for prev_decision
    user_file = USER_DIR / f"{country}_rdd_ready.dta"
    user_df = None
    if user_file.exists():
        try:
            user_df = pd.read_stata(user_file)
            print(f"  User data loaded: {len(user_df)} rows")
        except:
            pass

    years = COUNTRIES[country]
    consecutive = get_consecutive_pairs(years)

    log_df['year1'] = log_df['year1'].astype(int)
    log_df['year2'] = log_df['year2'].astype(int)

    # Filter to consecutive elections only
    consecutive_mask = log_df.apply(
        lambda r: (r['year1'], r['year2']) in consecutive, axis=1
    )
    consec_df = log_df[consecutive_mask].copy()
    print(f"  Consecutive matches: {len(consec_df)}")

    consec_df['decision_lower'] = consec_df['decision'].str.lower()
    accepts = consec_df[consec_df['decision_lower'] == 'accept'].copy()
    reviews = consec_df[consec_df['decision_lower'] == 'review'].copy()
    print(f"  Accepts: {len(accepts)}, Reviews: {len(reviews)}")

    n_sample = 35

    # Sample accepts
    accept_sample = accepts.sample(n=min(n_sample, len(accepts)), random_state=42) if len(accepts) > 0 else pd.DataFrame()

    # For reviews, take all if less than 35, otherwise sample
    if len(reviews) <= n_sample:
        review_sample = reviews.copy()
    else:
        review_sample = reviews.sample(n=n_sample, random_state=42)

    # Generate rejected pairs from CLEA data
    print("  Generating rejected pairs...")
    clea_file = CLEA_DIR / f"{country}_clea_clean.dta"
    reject_sample = pd.DataFrame()

    if clea_file.exists():
        clea_df = pd.read_stata(clea_file)
        clea_df['year'] = clea_df['year'].astype(int)

        # Get accepted pair hashes to exclude
        accepted_hashes = set()
        for _, row in log_df.iterrows():
            h = frozenset([clean_name(row['candidate1']), clean_name(row['candidate2'])])
            accepted_hashes.add(h)

        rejected = []
        np.random.seed(42)

        for y1, y2 in consecutive[:3]:
            df1 = clea_df[clea_df['year'] == y1]
            df2 = clea_df[clea_df['year'] == y2]

            if len(df1) == 0 or len(df2) == 0:
                continue

            for _ in range(500):
                i1 = np.random.randint(len(df1))
                i2 = np.random.randint(len(df2))
                r1 = df1.iloc[i1]
                r2 = df2.iloc[i2]

                c1 = clean_name(r1['candidate'])
                c2 = clean_name(r2['candidate'])

                if frozenset([c1, c2]) in accepted_hashes:
                    continue

                sim = calculate_similarity(r1['candidate'], r2['candidate'])

                if 0.40 <= sim <= 0.65:
                    rejected.append({
                        'candidate1': r1['candidate'],
                        'candidate2': r2['candidate'],
                        'year1': y1,
                        'year2': y2,
                        'district1': r1.get('district', ''),
                        'district2': r2.get('district', ''),
                        'score': sim,
                        'decision': 'reject',
                        'confidence': 'low',
                        'reason': f'Rejected: similarity {sim:.2f}'
                    })

                    if len(rejected) >= n_sample:
                        break

            if len(rejected) >= n_sample:
                break

        if rejected:
            reject_sample = pd.DataFrame(rejected[:n_sample])

    print(f"  Generated {len(reject_sample)} rejected pairs")

    # Add confidence tier labels
    if len(accept_sample) > 0:
        accept_sample = accept_sample.copy()
        accept_sample['confidence_tier'] = 'high (auto-accept)'

    if len(review_sample) > 0:
        review_sample = review_sample.copy()
        review_sample['confidence_tier'] = 'medium (review)'

    if len(reject_sample) > 0:
        reject_sample = reject_sample.copy()
        reject_sample['confidence_tier'] = 'low (auto-reject)'

    validation = pd.concat([accept_sample, review_sample, reject_sample], ignore_index=True)

    if len(validation) > 0:
        validation['prev_decision'] = validation.apply(
            lambda r: check_prev_decision(
                r.get('candidate1', r.get('name1', '')),
                r.get('candidate2', r.get('name2', '')),
                user_df
            ), axis=1
        )
        validation['same person 1 Yes; 0 No'] = ''

        # Standardize column names
        if 'candidate1' in validation.columns:
            validation = validation.rename(columns={'candidate1': 'name1', 'candidate2': 'name2'})
        if 'score' in validation.columns:
            validation = validation.rename(columns={'score': 'similarity'})
        if 'decision' in validation.columns:
            validation = validation.rename(columns={'decision': 'v4_decision'})

        cols = ['name1', 'name2', 'year1', 'year2', 'district1', 'district2',
                'similarity', 'reason', 'v4_decision', 'confidence_tier',
                'prev_decision', 'same person 1 Yes; 0 No']
        cols = [c for c in cols if c in validation.columns]
        validation = validation[cols]

    output_file = OUTPUT_DIR / f"{country}_v4_validation.csv"
    validation.to_csv(output_file, index=False)

    print(f"\n  Saved: {output_file}")
    print(f"  Total rows: {len(validation)}")
    print(f"    - High (auto-accept): {len(accept_sample)}")
    print(f"    - Medium (review): {len(review_sample)}")
    print(f"    - Low (auto-reject): {len(reject_sample)}")

    return validation

def main():
    print("="*60)
    print("Creating V4 Validation Samples")
    print("="*60)

    for country in COUNTRIES:
        create_validation_sample(country)

    print("\n" + "="*60)
    print("DONE")
    print("="*60)

if __name__ == '__main__':
    main()
