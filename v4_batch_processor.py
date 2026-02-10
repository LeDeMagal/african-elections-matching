"""
V4 Name Matching Batch Processor
================================
Processes SSA countries sequentially with immediate review file generation.
Designed for efficient human review workflow:
- Processes one country at a time
- Generates review CSV immediately upon completion
- Tracks progress for resumption after interruption
- Notifies user when each country completes

Usage:
    python v4_batch_processor.py                    # Process all remaining countries
    python v4_batch_processor.py --country Kenya    # Process single country
    python v4_batch_processor.py --resume           # Resume from last checkpoint
    python v4_batch_processor.py --status           # Show processing status
    python v4_batch_processor.py --priority high    # Process high-priority countries first
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
import logging

# Import the V4 algorithm
from name_matching_v4 import (
    assign_candidate_ids_v4,
    OUTPUT_DIR,
    CLEA_CLEAN_DIR,
    COMMON_SURNAMES
)

try:
    import pandas as pd
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'pandas', '-q'])
    import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(r"C:\Users\eclmdm\Dropbox\Elections Africa")
MANUAL_REVIEW_DIR = PROJECT_ROOT / "Output" / "manual_review"
PROGRESS_FILE = OUTPUT_DIR / "batch_progress.json"
LOG_FILE = OUTPUT_DIR / "batch_processing.log"

# Countries already processed
COMPLETED_COUNTRIES = {'Malawi', 'Ghana', 'Zambia'}

# All SSA countries to process (matching actual file names)
ALL_COUNTRIES = [
    'Botswana', 'Benin', 'Burkina_Faso', 'Cameroon', 'Côte_dIvoire',
    'Ethiopia', 'Gambia', 'Guinea', 'Kenya', 'Lesotho', 'Liberia',
    'Madagascar', 'Mauritius', 'Mozambique', 'Namibia', 'Niger',
    'Nigeria', 'Rwanda', 'Senegal', 'Sierra_Leone', 'South_Africa',
    'Tanzania', 'Togo', 'Uganda', 'Zimbabwe',
    # Additional countries found in CLEA
    'Angola', 'Burundi', 'Cape_Verde', 'Comoros', 'Djibouti',
    'Equatorial_Guinea', 'Eswatini', 'Gabon', 'Guinea-Bissau',
    'Seychelles', 'Somaliland'
]

# Priority tiers (based on data size and research importance)
PRIORITY_HIGH = [
    'Nigeria', 'Kenya', 'Uganda', 'South_Africa', 'Tanzania',
    'Ethiopia', 'Zimbabwe', 'Mozambique', 'Senegal'
]
PRIORITY_MEDIUM = [
    'Côte_dIvoire', 'Burkina_Faso', 'Madagascar', 'Cameroon',
    'Niger', 'Benin', 'Mauritius', 'Lesotho', 'Liberia',
    'Sierra_Leone', 'Botswana', 'Namibia', 'Togo', 'Gambia'
]
PRIORITY_LOW = [
    'Rwanda', 'Guinea', 'Angola', 'Burundi', 'Cape_Verde',
    'Comoros', 'Djibouti', 'Equatorial_Guinea', 'Eswatini',
    'Gabon', 'Guinea-Bissau', 'Seychelles', 'Somaliland'
]

# File size tiers for processing time estimates (KB)
SIZE_TIERS = {
    'large': 2000,    # > 2MB: Nigeria, Kenya, Mauritius, Cote d'Ivoire, Lesotho, Uganda
    'medium': 500,    # 500KB - 2MB
    'small': 0        # < 500KB
}

# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging():
    """Configure logging to file and console."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(LOG_FILE, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

# ============================================================================
# PROGRESS TRACKING
# ============================================================================

def load_progress() -> Dict:
    """Load progress from checkpoint file."""
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {
        'completed': list(COMPLETED_COUNTRIES),
        'in_progress': None,
        'failed': [],
        'timestamps': {},
        'stats': {}
    }

def save_progress(progress: Dict):
    """Save progress to checkpoint file."""
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2)

def get_remaining_countries(progress: Dict) -> List[str]:
    """Get list of countries not yet processed."""
    completed = set(progress.get('completed', []))
    return [c for c in ALL_COUNTRIES if c not in completed]

# ============================================================================
# FILE DISCOVERY
# ============================================================================

def find_clea_file(country: str) -> Optional[Path]:
    """Find the CLEA clean file for a country."""
    # Try exact match first
    exact = CLEA_CLEAN_DIR / f"{country}_clea_clean.dta"
    if exact.exists():
        return exact

    # Try case-insensitive search
    for f in CLEA_CLEAN_DIR.glob("*_clea_clean.dta"):
        if f.stem.lower().replace('_clea_clean', '') == country.lower().replace('_', ' ').replace(' ', '_'):
            return f

    # Try partial match
    for f in CLEA_CLEAN_DIR.glob("*_clea_clean.dta"):
        if country.lower().replace('_', '') in f.stem.lower().replace('_', ''):
            return f

    return None

def get_file_size_kb(filepath: Path) -> float:
    """Get file size in KB."""
    return filepath.stat().st_size / 1024

def estimate_processing_time(size_kb: float) -> str:
    """Estimate processing time based on file size."""
    # Based on validation countries:
    # Ghana (1552 KB) ~ 2-3 min, Malawi (1740 KB) ~ 2-3 min
    if size_kb > SIZE_TIERS['large']:
        return "5-10 minutes"
    elif size_kb > SIZE_TIERS['medium']:
        return "2-5 minutes"
    else:
        return "< 2 minutes"

# ============================================================================
# REVIEW FILE GENERATION
# ============================================================================

def create_review_csv(country: str, matches_log: pd.DataFrame) -> Optional[Path]:
    """
    Create a well-structured manual review CSV for a country.
    Optimized for efficient human review.
    """
    MANUAL_REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    if matches_log.empty:
        logger.info(f"No matches log for {country}")
        return None

    # Get review cases
    reviews = matches_log[matches_log['decision'] == 'review'].copy()

    if reviews.empty:
        logger.info(f"No review cases for {country}")
        return None

    # Sort by confidence (medium first, then low) and score
    confidence_order = {'medium': 0, 'low': 1}
    reviews['conf_order'] = reviews['confidence'].map(confidence_order)
    reviews = reviews.sort_values(['conf_order', 'score'], ascending=[True, False])
    reviews = reviews.drop(columns=['conf_order'])

    # Add columns for manual review
    reviews['same_person'] = ''  # 1 = Yes, 0 = No, ? = Unsure
    reviews['notes'] = ''
    reviews['reviewer'] = ''
    reviews['review_date'] = ''

    # Reorder columns for easier review
    col_order = [
        'candidate1', 'candidate2',
        'district1', 'district2',
        'year1', 'year2',
        'score', 'confidence', 'reason',
        'same_person', 'notes', 'reviewer', 'review_date'
    ]
    reviews = reviews[[c for c in col_order if c in reviews.columns]]

    # Save
    review_file = MANUAL_REVIEW_DIR / f"{country}_v4_review.csv"
    reviews.to_csv(review_file, index=False)

    return review_file

def create_summary_for_review(country: str, df: pd.DataFrame,
                               matches_log: pd.DataFrame,
                               processing_time: float) -> Dict:
    """Create summary statistics for a processed country."""
    n_obs = len(df)
    n_unique = df['cID_v4'].nunique()
    repeat_counts = df.groupby('cID_v4').size()
    n_repeat = (repeat_counts > 1).sum()
    max_app = repeat_counts.max() if len(repeat_counts) > 0 else 0

    n_accepts = len(matches_log[matches_log['decision'] == 'accept']) if not matches_log.empty else 0
    n_reviews = len(matches_log[matches_log['decision'] == 'review']) if not matches_log.empty else 0

    # Convert numpy types to native Python for JSON serialization
    return {
        'country': country,
        'n_observations': int(n_obs),
        'n_unique_candidates': int(n_unique),
        'n_repeat_candidates': int(n_repeat),
        'max_appearances': int(max_app),
        'n_auto_accepts': int(n_accepts),
        'n_for_review': int(n_reviews),
        'review_rate': f"{100*n_reviews/(n_accepts+n_reviews):.1f}%" if (n_accepts+n_reviews) > 0 else "N/A",
        'processing_time_sec': round(processing_time, 1)
    }

# ============================================================================
# MAIN PROCESSING
# ============================================================================

def process_country(country: str, progress: Dict) -> bool:
    """
    Process a single country with V4 algorithm.
    Returns True if successful, False otherwise.
    """
    import time

    logger.info(f"\n{'='*60}")
    logger.info(f"STARTING: {country}")
    logger.info(f"{'='*60}")

    # Find CLEA file
    clea_file = find_clea_file(country)
    if clea_file is None:
        logger.error(f"CLEA file not found for {country}")
        return False

    size_kb = get_file_size_kb(clea_file)
    est_time = estimate_processing_time(size_kb)
    logger.info(f"File: {clea_file.name} ({size_kb:.0f} KB)")
    logger.info(f"Estimated time: {est_time}")

    # Update progress
    progress['in_progress'] = country
    save_progress(progress)

    start_time = time.time()

    try:
        # Load data
        df = pd.read_stata(clea_file)
        logger.info(f"Loaded {len(df):,} observations")

        # Run V4 algorithm
        df_matched, matches_log = assign_candidate_ids_v4(df, country)

        processing_time = time.time() - start_time

        # Save matched data
        output_file = OUTPUT_DIR / f"{country}_matched_v4.dta"
        df_matched.to_stata(output_file, write_index=False, version=118)

        csv_file = OUTPUT_DIR / f"{country}_matched_v4.csv"
        df_matched.to_csv(csv_file, index=False)

        # Save full matches log
        if not matches_log.empty:
            log_file = OUTPUT_DIR / f"{country}_matches_log_v4.csv"
            matches_log.to_csv(log_file, index=False)

        # Create review file (critical for workflow)
        review_file = create_review_csv(country, matches_log)

        # Generate summary
        summary = create_summary_for_review(country, df_matched, matches_log, processing_time)

        # Update progress
        progress['completed'].append(country)
        progress['in_progress'] = None
        progress['timestamps'][country] = datetime.now().isoformat()
        progress['stats'][country] = summary
        save_progress(progress)

        # Notify user
        logger.info(f"\n{'='*60}")
        logger.info(f"COMPLETED: {country}")
        logger.info(f"{'='*60}")
        logger.info(f"Processing time: {processing_time:.1f} seconds")
        logger.info(f"Observations: {summary['n_observations']:,}")
        logger.info(f"Unique candidates: {summary['n_unique_candidates']:,}")
        logger.info(f"Auto-accepted: {summary['n_auto_accepts']:,}")
        logger.info(f"For review: {summary['n_for_review']:,}")
        if review_file:
            logger.info(f"\n>>> REVIEW FILE READY: {review_file}")
        logger.info(f"{'='*60}\n")

        return True

    except Exception as e:
        logger.error(f"ERROR processing {country}: {str(e)}")
        progress['failed'].append({'country': country, 'error': str(e)})
        progress['in_progress'] = None
        save_progress(progress)
        return False

def process_batch(countries: List[str], progress: Dict):
    """Process a batch of countries sequentially."""
    total = len(countries)

    for i, country in enumerate(countries, 1):
        logger.info(f"\n[{i}/{total}] Processing {country}...")

        success = process_country(country, progress)

        if success:
            remaining = total - i
            if remaining > 0:
                logger.info(f">>> {remaining} countries remaining")
                logger.info(f">>> You can review {country} while processing continues")
        else:
            logger.warning(f"Failed to process {country}, continuing with next...")

def get_ordered_countries(priority: str = 'default') -> List[str]:
    """Get countries in processing order based on priority."""
    progress = load_progress()
    remaining = get_remaining_countries(progress)

    if priority == 'high':
        # High priority first
        ordered = []
        for c in PRIORITY_HIGH:
            if c in remaining:
                ordered.append(c)
        for c in PRIORITY_MEDIUM:
            if c in remaining:
                ordered.append(c)
        for c in PRIORITY_LOW:
            if c in remaining:
                ordered.append(c)
        # Add any not in priority lists
        for c in remaining:
            if c not in ordered:
                ordered.append(c)
        return ordered

    elif priority == 'small_first':
        # Small files first (quick wins)
        sizes = []
        for c in remaining:
            f = find_clea_file(c)
            if f:
                sizes.append((c, get_file_size_kb(f)))
            else:
                sizes.append((c, float('inf')))
        sizes.sort(key=lambda x: x[1])
        return [c for c, _ in sizes]

    elif priority == 'large_first':
        # Large files first (get them done)
        sizes = []
        for c in remaining:
            f = find_clea_file(c)
            if f:
                sizes.append((c, get_file_size_kb(f)))
            else:
                sizes.append((c, 0))
        sizes.sort(key=lambda x: -x[1])
        return [c for c, _ in sizes]

    else:
        # Default: as listed
        return remaining

def show_status():
    """Display current processing status."""
    progress = load_progress()

    print("\n" + "="*70)
    print("V4 NAME MATCHING - BATCH PROCESSING STATUS")
    print("="*70)

    completed = progress.get('completed', [])
    failed = progress.get('failed', [])
    in_progress = progress.get('in_progress')
    remaining = get_remaining_countries(progress)

    print(f"\nCompleted: {len(completed)}")
    for c in completed:
        stats = progress.get('stats', {}).get(c, {})
        n_review = stats.get('n_for_review', '?')
        print(f"  - {c}: {n_review} items for review")

    if in_progress:
        print(f"\nIn Progress: {in_progress}")

    if failed:
        print(f"\nFailed: {len(failed)}")
        for f in failed:
            print(f"  - {f['country']}: {f['error']}")

    print(f"\nRemaining: {len(remaining)}")
    for c in remaining[:10]:
        f = find_clea_file(c)
        if f:
            size = get_file_size_kb(f)
            est = estimate_processing_time(size)
            print(f"  - {c} ({size:.0f} KB, est. {est})")
        else:
            print(f"  - {c} (file not found)")
    if len(remaining) > 10:
        print(f"  ... and {len(remaining)-10} more")

    # Review files ready
    print("\n" + "-"*70)
    print("REVIEW FILES READY:")
    print("-"*70)
    review_files = list(MANUAL_REVIEW_DIR.glob("*_v4_review.csv"))
    if review_files:
        for rf in review_files:
            df = pd.read_csv(rf)
            print(f"  {rf.name}: {len(df)} items")
    else:
        print("  None yet")

    print("\n" + "="*70)

# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='V4 Name Matching Batch Processor',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python v4_batch_processor.py                    # Process all remaining
  python v4_batch_processor.py --country Kenya    # Process single country
  python v4_batch_processor.py --priority high    # High-priority first
  python v4_batch_processor.py --status           # Show status
  python v4_batch_processor.py --resume           # Resume after interruption
        """
    )

    parser.add_argument('--country', type=str, help='Process a single country')
    parser.add_argument('--priority', choices=['high', 'small_first', 'large_first', 'default'],
                        default='default', help='Processing order priority')
    parser.add_argument('--status', action='store_true', help='Show processing status')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    parser.add_argument('--limit', type=int, help='Process only N countries')
    parser.add_argument('--list', action='store_true', help='List countries and exit')
    parser.add_argument('--yes', '-y', action='store_true', help='Skip confirmation prompt')

    args = parser.parse_args()

    # Create directories
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MANUAL_REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    if args.status:
        show_status()
        return

    if args.list:
        countries = get_ordered_countries(args.priority)
        print(f"\nCountries to process ({len(countries)}):")
        for i, c in enumerate(countries, 1):
            f = find_clea_file(c)
            if f:
                size = get_file_size_kb(f)
                print(f"  {i}. {c} ({size:.0f} KB)")
            else:
                print(f"  {i}. {c} (file not found)")
        return

    progress = load_progress()

    if args.country:
        # Single country mode
        if args.country in progress.get('completed', []):
            print(f"{args.country} already processed. Use --resume to reprocess.")
            return
        process_country(args.country, progress)
    else:
        # Batch mode
        countries = get_ordered_countries(args.priority)

        if args.limit:
            countries = countries[:args.limit]

        if not countries:
            print("All countries already processed!")
            show_status()
            return

        print(f"\nWill process {len(countries)} countries:")
        for c in countries[:5]:
            print(f"  - {c}")
        if len(countries) > 5:
            print(f"  ... and {len(countries)-5} more")

        print("\nProcessing will begin. Review files will be generated as each country completes.")
        print("You can start reviewing while processing continues.\n")

        if not args.yes:
            input("Press Enter to start (Ctrl+C to cancel)...")

        process_batch(countries, progress)

        print("\n" + "="*70)
        print("BATCH PROCESSING COMPLETE")
        print("="*70)
        show_status()

if __name__ == '__main__':
    main()
