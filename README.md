# Name Matching Algorithm for African Legislative Elections

A component-aware fuzzy name matching algorithm designed for linking candidates across elections in sub-Saharan Africa. Developed for use with the [Constituency-Level Elections Archive (CLEA)](http://www.electiondataarchive.org).

## Overview

Tracking individual candidates across elections is essential for studying incumbency effects, political careers, and electoral competition. However, electoral datasets for sub-Saharan Africa typically lack unique candidate identifiers. The same individual may appear with different name spellings, orderings, or transliterations across elections.

This algorithm addresses this challenge through:

- **Component-aware matching**: Separately identifies and scores surname vs. given name components, rather than treating the full name as a single string
- **Frequency-based surname detection**: Identifies surnames by within-country frequency rather than assuming a fixed name order, accommodating diverse naming conventions across Africa
- **Country-specific common surname handling**: Applies stricter matching thresholds when candidates share high-frequency surnames (e.g., Banda in Malawi, Ochieng in Kenya)
- **Consecutive election matching**: Compares candidates only across adjacent election years, reducing false positives from compounding name variation
- **Confidence-tiered output**: Classifies matches as high-confidence (auto-accept), medium-confidence (manual review), or low-confidence (auto-reject)
- **Transitive grouping**: Uses Union-Find to assign consistent candidate IDs across multiple elections

## Algorithm

1. **Surname identification** — For each candidate, the most frequent name component in the country-year is identified as the likely surname
2. **Component-level scoring** — Jaro-Winkler similarity is computed separately for surnames (weight: 0.6) and given names (weight: 0.4), with a district-match bonus
3. **Confidence classification** — Pairs are classified as high (auto-accept), medium (manual review), or low (auto-reject) based on score thresholds and contextual signals
4. **Transitive grouping** — Accepted matches are grouped via Union-Find to assign unique candidate IDs

## Files

| File | Description |
|------|-------------|
| `name_matching_v4.py` | Core algorithm: component-aware matching, surname detection, confidence scoring |
| `v4_batch_processor.py` | Batch processing engine with progress tracking and resume capability |
| `apply_review_decisions.py` | Applies manual review decisions to finalize candidate IDs |
| `create_v4_validation.py` | Creates stratified validation samples for algorithm evaluation |

## Requirements

```
pip install -r requirements.txt
```

- Python 3.10+
- pandas >= 2.0
- numpy >= 1.24
- jellyfish >= 1.0

## Usage

### Single country
```python
from name_matching_v4 import assign_candidate_ids_v4
import pandas as pd

df = pd.read_stata("Kenya_clea_clean.dta")
result_df, matches_log = assign_candidate_ids_v4(df, "Kenya")
```

### Batch processing
```bash
python v4_batch_processor.py --resume --yes    # Process all remaining countries
python v4_batch_processor.py --country Kenya   # Single country
python v4_batch_processor.py --status          # Show progress
```

### Apply manual review
```bash
python apply_review_decisions.py
```

## Data

This algorithm is designed for use with CLEA data. The data itself is not included in this repository. To obtain the data, visit the [CLEA website](http://www.electiondataarchive.org).

## Citation

If you use this code, please cite:

> [Authors]. "Incumbency Effects in Sub-Saharan African Legislatures." [Journal, forthcoming].

And the data source:

> Kollman, Ken, Allen Hicken, Daniele Caramani, David Backer, and David Lublin. 2025. *Constituency-Level Elections Archive*. Produced and distributed by Ann Arbor, MI: Center for Political Studies, University of Michigan. http://www.electiondataarchive.org.

## License

MIT
