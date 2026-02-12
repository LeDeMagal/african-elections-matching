"""
Name Matching Algorithm v4
==========================
Addresses V3's high false positive rate in the medium tier (77-94%).

KEY CHANGES FROM V3:
1. Surname detection by frequency, not position (handles variable name order)
2. Component-level matching: separate surname vs given name scores
3. Common surname + different first names = REJECT
4. District mismatch + borderline similarity = REJECT

HARD REJECTION RULES:
1. Surname score < 0.80
2. Common surname + given name score < 0.85
3. Different district + overall similarity < 0.85
4. Given name score < 0.50 AND no initial match
5. Initials contradict

AUTO-ACCEPT RULES:
1. Surname >= 0.95 + (given >= 0.85 OR initials match) + no district conflict
2. Name reordering + district match/similar
3. Very high overall similarity (>= 0.95)

REVIEW: Everything else (should be much smaller tier)
"""

import sys
from pathlib import Path
from collections import defaultdict
import re
from typing import Dict, List, Tuple, Set, Optional

try:
    import pandas as pd
    import numpy as np
    from rapidfuzz import fuzz
    from rapidfuzz.distance import JaroWinkler
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install',
                          'pandas', 'numpy', 'rapidfuzz', '-q'])
    import pandas as pd
    import numpy as np
    from rapidfuzz import fuzz
    from rapidfuzz.distance import JaroWinkler

# Paths
PROJECT_ROOT = Path(r"C:\Users\eclmdm\Dropbox\Elections Africa")
CLEA_CLEAN_DIR = PROJECT_ROOT / "Output" / "CLEA_clean"
OUTPUT_DIR = PROJECT_ROOT / "Output" / "name_matching_v4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Validation countries
VALIDATION_COUNTRIES = ['Malawi', 'Ghana', 'Zambia']

# Titles to remove
TITLES = [
    r'\bMR\.?\b', r'\bMRS\.?\b', r'\bMS\.?\b', r'\bMISS\b',
    r'\bDR\.?\b', r'\bHON\.?\b', r'\bHONOURABLE\b', r'\bHONORABLE\b',
    r'\bCHIEF\b', r'\bREV\.?\b', r'\bREVEREND\b', r'\bPROF\.?\b', r'\bPROFESSOR\b',
    r'\bSIR\b', r'\bMADAM\b', r'\bDAME\b', r'\bLORD\b', r'\bLADY\b',
    r'\bCAPTAIN\b', r'\bCAPT\.?\b', r'\bMAJOR\b', r'\bMAJ\.?\b',
    r'\bGENERAL\b', r'\bGEN\.?\b', r'\bLT\.?\b', r'\bLIEUTENANT\b',
    r'\bCOLONEL\b', r'\bCOL\.?\b', r'\bCOMMANDER\b', r'\bCOMDR\.?\b',
    r'\bADMIRAL\b', r'\bBRIGADIER\b', r'\bBRIG\.?\b',
    r'\bFLT\.?LT\.?\b', r'\bFLIGHT\s+LIEUTENANT\b',
    r'\bALHAJI\b', r'\bALHAJIA\b', r'\bALH\.?\b', r'\bHAJIA\b', r'\bHAJI\b',
    r'\bNAA\b', r'\bNANA\b', r'\bOTUMFUO\b', r'\bNII\b', r'\bNAI\b',
    r'\bTOGBE\b', r'\bTOGBUI\b', r'\bMAMA\b', r'\bOBAA\b',
    r'\bCARDINAL\b', r'\bBISHOP\b', r'\bARCHBISHOP\b', r'\bPASTOR\b',
    r'\bELDER\b', r'\bAPOSTLE\b', r'\bEVANGELIST\b', r'\bIMAN\b', r'\bSHEIKH\b',
    r'\bPRINCE\b', r'\bPRINCESS\b', r'\bKING\b', r'\bQUEEN\b',
    r'\bJUSTICE\b', r'\bJUDGE\b', r'\bESQ\.?\b', r'\bESQUIRE\b',
    r'\bENG\.?\b', r'\bENGINEER\b', r'\bARC\.?\b', r'\bARCHITECT\b',
    r'\bBARRISTER\b', r'\bSOLICITOR\b', r'\bQC\b', r'\bSC\b',
    r'\(RTD\)', r'\(RTRD\)', r'\(RETD\)', r'\(RETIRED\)',
    r'\(MRS\)', r'\(MS\)', r'\(MISS\)', r'\(MR\)',
    r'\(DR\)', r'\(PROF\)', r'\(ING\)', r'\(MAJOR\)', r'\(ENG\)',
]

# Common surnames by country - these require stricter matching on given names
# Expanded lists based on validation results
# Common surnames require stricter given name matching to avoid false positives
COMMON_SURNAMES = {
    'MALAWI': {
        'BANDA', 'PHIRI', 'TEMBO', 'MWALE', 'KAMANGA', 'CHIRWA',
        'NYIRENDA', 'GONDWE', 'MBEWE', 'NKHOMA', 'MSISKA', 'KAUNDA',
        'NG\'OMBE', 'MKANDAWIRE', 'JERE', 'MOYO', 'KACHINGWE', 'CHIUME',
        'NTHARA', 'KAYIRA', 'CHISI', 'MSOWOYA', 'CHILIMA', 'CHAKWERA'
    },
    'ZAMBIA': {
        'BANDA', 'PHIRI', 'TEMBO', 'MWAMBA', 'NYAMBE', 'MULENGA',
        'MWANSA', 'LUNGU', 'MUMBA', 'CHISHIMBA', 'ZULU', 'CHANDA',
        'CHITALU', 'MWILA', 'BWALYA', 'MUSONDA', 'NG\'ANDU', 'KABWE',
        'NAWA', 'SIMUKONDA', 'SIAME', 'MWAPE', 'MUTALE', 'SAKALA'
    },
    'GHANA': {
        'MENSAH', 'OWUSU', 'ASANTE', 'ADJEI', 'BOATENG', 'OSEI',
        'AGYEMANG', 'APPIAH', 'AMOAH', 'KWARTENG', 'ANTWI', 'OFORI',
        'ACHEAMPONG', 'ADDO', 'AGYEN', 'AMPONSAH', 'ASARE', 'DAPAAH',
        'DONKOR', 'GYAMFI', 'KOFI', 'KWAME', 'NYARKO', 'OPPONG',
        'QUAYE', 'SARPONG', 'TETTEH', 'YAW', 'AMISSAH', 'ASAMOAH'
    },
    # Additional countries for deployment
    'KENYA': {
        'ODHIAMBO', 'OTIENO', 'OCHIENG', 'WANJIKU', 'KAMAU', 'MWANGI',
        'NJOROGE', 'KIPCHOGE', 'KOSGEI', 'CHERUIYOT', 'KIPRUTO', 'MUTUA',
        'MUSYOKA', 'KIPTOO', 'KIMANI', 'WAFULA', 'SIMIYU', 'BARASA',
        'OMONDI', 'OKELLO', 'ACHIENG', 'AWUOR', 'ANYANGO', 'ADHIAMBO'
    },
    'NIGERIA': {
        'MOHAMMED', 'IBRAHIM', 'ABDULLAHI', 'ALIYU', 'ABUBAKAR', 'SANI',
        'MUSA', 'YUSUF', 'AHMED', 'ADAMU', 'BELLO', 'YAKUBU',
        'OKONKWO', 'OKAFOR', 'NWOSU', 'ONYEKA', 'CHUKWU', 'IGWE',
        'ADEYEMI', 'OGUNDIMU', 'AJAYI', 'OLAWALE', 'BAKARE', 'LAWAL'
    },
    'UGANDA': {
        'MUSEVENI', 'SSEMAKULA', 'KYAGULANYI', 'BYANYIMA', 'TUMWINE',
        'KATEGAYA', 'MUKIIBI', 'SSEMPALA', 'NSUBUGA', 'KAYIIRA',
        'OKELLO', 'ODONGO', 'ACHOLI', 'OPIO', 'OTIM', 'OKOT'
    },
    'TANZANIA': {
        'MWINYI', 'MKAPA', 'KIKWETE', 'MAGUFULI', 'HASSAN', 'SALIM',
        'KAWAWA', 'SHIJA', 'MREMA', 'MTEI', 'MSUYA', 'MALECELA'
    },
    'ZIMBABWE': {
        'MOYO', 'NCUBE', 'NDLOVU', 'DUBE', 'SIBANDA', 'MPOFU',
        'CHINAMASA', 'MNANGAGWA', 'MUGABE', 'TSVANGIRAI', 'BITI',
        'CHAMISA', 'MUJURU', 'DABENGWA', 'NKOMO', 'CHIWENGA'
    },
    'SOUTH_AFRICA': {
        'ZUMA', 'MANDELA', 'MBEKI', 'RAMAPHOSA', 'BUTHELEZI', 'HANI',
        'SISULU', 'TAMBO', 'NKOSI', 'DLAMINI', 'NDLOVU', 'MKHIZE',
        'MOTLANTHE', 'KHUMALO', 'NGCOBO', 'MTHEMBU', 'NAIDOO', 'PILLAY'
    },
    'BOTSWANA': {
        'KHAMA', 'MASIRE', 'MOGAE', 'SERETSE', 'MOLEFE', 'MOITOI',
        'KGOSITSILE', 'MODISE', 'MAGANG', 'KWELAGOBE'
    },
    'SENEGAL': {
        'DIOP', 'NDIAYE', 'FALL', 'DIALLO', 'GUEYE', 'SOW',
        'SARR', 'BA', 'SALL', 'WADE', 'THIAM', 'MBAYE'
    },
    'COTE_DIVOIRE': {
        'OUATTARA', 'BEDIE', 'GBAGBO', 'KONAN', 'BAMBA', 'COULIBALY',
        'DIABY', 'KONE', 'TOURE', 'SANOGO', 'YAO', 'KOUASSI'
    },
}

# Build a combined set for quick lookup
ALL_COMMON_SURNAMES = set()
for surnames in COMMON_SURNAMES.values():
    ALL_COMMON_SURNAMES.update(surnames)


def preprocess(name: str) -> Dict:
    """
    Preprocess a name: uppercase, remove titles, extract components.
    """
    if pd.isna(name) or not name:
        return {
            'original': '',
            'cleaned': '',
            'tokens': [],
            'initials': [],
            'full_names': [],
            'all_initials': ''
        }

    name = str(name).upper().strip()

    # Remove titles
    for title in TITLES:
        name = re.sub(title, '', name, flags=re.IGNORECASE)

    # Remove punctuation except periods
    name = re.sub(r"[^\w\s\.]", ' ', name)
    name = re.sub(r'\.', ' ', name)
    name = ' '.join(name.split())

    tokens = name.split()

    initials = []
    full_names = []

    for t in tokens:
        if len(t) == 1:
            initials.append(t)
        else:
            full_names.append(t)

    all_initials = ''.join(t[0] for t in tokens if t)

    return {
        'original': str(name),
        'cleaned': name,
        'tokens': tokens,
        'initials': initials,
        'full_names': full_names,
        'all_initials': all_initials
    }


def identify_surname(full_names: List[str], country: str = None) -> Tuple[Optional[str], List[str]]:
    """
    Identify the surname from a list of name tokens.

    KEY CHANGE: Uses surname frequency lists to identify surname
    regardless of position in name.

    Strategy:
    1. If a known common surname appears, that's the surname
    2. If multiple common surnames, take the last one
    3. If no known surname, assume last token is surname

    Returns:
        (surname, given_names)
    """
    if not full_names:
        return None, []

    # Get country-specific common surnames (or use all)
    if country and country.upper() in COMMON_SURNAMES:
        known_surnames = COMMON_SURNAMES[country.upper()]
    else:
        known_surnames = ALL_COMMON_SURNAMES

    # Find all tokens that are known surnames
    surname_indices = []
    for i, name in enumerate(full_names):
        if name in known_surnames:
            surname_indices.append(i)

    if surname_indices:
        # If multiple known surnames, take the last one
        surname_idx = surname_indices[-1]
        surname = full_names[surname_idx]
        given_names = [n for i, n in enumerate(full_names) if i != surname_idx]
    else:
        # Default: last token is surname
        surname = full_names[-1]
        given_names = full_names[:-1]

    return surname, given_names


def calculate_given_name_score(given1: List[str], given2: List[str]) -> Tuple[float, bool, int]:
    """
    Calculate similarity between given names.

    Returns:
        (score, has_exact_match, n_matches)
    """
    if not given1 or not given2:
        # If one has no given names, we can't compare
        return 0.0, False, 0

    # Find exact matches
    set1 = set(given1)
    set2 = set(given2)
    exact_matches = set1 & set2
    n_exact = len(exact_matches)

    has_exact = n_exact > 0

    # Calculate fuzzy matches for remaining
    remaining1 = list(set1 - exact_matches)
    remaining2 = list(set2 - exact_matches)

    n_fuzzy = 0
    for g1 in remaining1:
        for g2 in remaining2:
            if JaroWinkler.normalized_similarity(g1, g2) >= 0.85:
                n_fuzzy += 1
                break

    total_matches = n_exact + n_fuzzy
    max_possible = max(len(given1), len(given2))

    if max_possible == 0:
        score = 0.0
    else:
        score = total_matches / max_possible

    return score, has_exact, total_matches


def check_initial_match(p1: Dict, p2: Dict, given1: List[str], given2: List[str]) -> Tuple[bool, bool]:
    """
    Check if initials from one record match given names in the other.

    Returns:
        (initials_compatible, initials_expand)
    """
    init1 = set(p1['initials'])
    init2 = set(p2['initials'])

    first_letters1 = set(g[0] for g in given1 if g)
    first_letters2 = set(g[0] for g in given2 if g)

    # All initials from both sources
    all_init1 = init1 | first_letters1
    all_init2 = init2 | first_letters2

    # Check for contradiction
    contradicts = False
    if init1:
        if not init1.issubset(all_init2):
            contradicts = True
    if init2:
        if not init2.issubset(all_init1):
            contradicts = True

    compatible = not contradicts

    # Check for expansion
    expands = False
    if init1 and not init2:
        if init1.issubset(first_letters2):
            expands = True
    elif init2 and not init1:
        if init2.issubset(first_letters1):
            expands = True
    # Also detect expansion when one side has no full given names
    # but has initials compatible with the other side's name set
    if not expands and not given1 and init1 and (given2 or init2):
        if init1.issubset(all_init2):
            expands = True
    if not expands and not given2 and init2 and (given1 or init1):
        if init2.issubset(all_init1):
            expands = True

    return compatible, expands


def clean_district(district: str) -> str:
    """Standardize district name."""
    if pd.isna(district) or not district:
        return ""
    district = str(district).upper().strip()
    district = re.sub(r'[^\w\s]', ' ', district)
    return ' '.join(district.split())


def get_district_base(district: str) -> str:
    """Get base district name without modifiers."""
    d = clean_district(district)
    modifiers = [
        'EAST', 'WEST', 'NORTH', 'SOUTH', 'CENTRAL',
        'RURAL', 'URBAN', 'OUTER', 'INNER', 'UPPER', 'LOWER',
        'COUNTY', 'CONSTITUENCY', 'DISTRICT', 'MUNICIPALITY',
        'METROPOLITAN', 'MUNICIPAL', 'CITY'
    ]
    words = [w for w in d.split() if w not in modifiers]
    return ' '.join(words)


def match_district(d1: str, d2: str) -> Dict:
    """Match districts and determine relationship."""
    c1 = clean_district(d1)
    c2 = clean_district(d2)

    if not c1 or not c2:
        return {'match_type': 'missing', 'score': 0.5, 'same': False, 'different': False}

    if c1 == c2:
        return {'match_type': 'exact', 'score': 1.0, 'same': True, 'different': False}

    base1 = get_district_base(d1)
    base2 = get_district_base(d2)

    if base1 and base2 and base1 == base2:
        return {'match_type': 'same_region', 'score': 0.85, 'same': True, 'different': False}

    fuzzy_score = fuzz.ratio(c1, c2) / 100

    if fuzzy_score >= 0.80:
        return {'match_type': 'fuzzy', 'score': fuzzy_score, 'same': True, 'different': False}

    # Clearly different
    return {'match_type': 'different', 'score': fuzzy_score, 'same': False, 'different': True}


def decide_match_v4(name1: str, name2: str, district1: str, district2: str,
                    country: str = None) -> Dict:
    """
    V4 decision logic with component-aware matching.
    """
    # Preprocess names
    p1 = preprocess(name1)
    p2 = preprocess(name2)

    if not p1['full_names'] or not p2['full_names']:
        return {
            'decision': 'reject',
            'confidence': 'high',
            'reason': 'Empty or invalid name',
            'score': 0,
            'details': {}
        }

    # Identify surnames (position-independent)
    surname1, given1 = identify_surname(p1['full_names'], country)
    surname2, given2 = identify_surname(p2['full_names'], country)

    # Calculate surname similarity
    if surname1 and surname2:
        surname_score = JaroWinkler.normalized_similarity(surname1, surname2)
        surname_exact = (surname1 == surname2)
    else:
        surname_score = 0
        surname_exact = False

    # Check if common surname
    is_common_surname = False
    if country and country.upper() in COMMON_SURNAMES:
        country_surnames = COMMON_SURNAMES[country.upper()]
        is_common_surname = (surname1 in country_surnames) or (surname2 in country_surnames)
    else:
        is_common_surname = (surname1 in ALL_COMMON_SURNAMES) or (surname2 in ALL_COMMON_SURNAMES)

    # Calculate given name similarity
    given_score, has_given_exact, n_given_matches = calculate_given_name_score(given1, given2)

    # Check initials
    initials_compatible, initials_expand = check_initial_match(p1, p2, given1, given2)

    # Match districts
    dist = match_district(district1, district2)

    # Calculate overall similarity for logging
    if p1['cleaned'] and p2['cleaned']:
        token_score = fuzz.token_sort_ratio(p1['cleaned'], p2['cleaned']) / 100
        jw_score = JaroWinkler.normalized_similarity(p1['cleaned'], p2['cleaned'])
        overall_score = 0.6 * token_score + 0.4 * jw_score
    else:
        overall_score = 0

    # Check for reordering (same tokens, different order)
    is_reordered = (sorted(p1['full_names']) == sorted(p2['full_names'])) and len(p1['full_names']) > 1

    details = {
        'surname1': surname1,
        'surname2': surname2,
        'given1': given1,
        'given2': given2,
        'surname_score': surname_score,
        'surname_exact': surname_exact,
        'is_common_surname': is_common_surname,
        'given_score': given_score,
        'has_given_exact': has_given_exact,
        'n_given_matches': n_given_matches,
        'initials_compatible': initials_compatible,
        'initials_expand': initials_expand,
        'district': dist,
        'overall_score': overall_score,
        'is_reordered': is_reordered
    }

    # ========== V4 HARD REJECTION RULES ==========

    # Rule 1: Surname score < 0.80 (different surnames)
    if surname_score < 0.80:
        return {
            'decision': 'reject',
            'confidence': 'high',
            'reason': f"Surname mismatch: {surname1} vs {surname2} (score={surname_score:.2f})",
            'score': overall_score,
            'details': details
        }

    # Rule 2: Common surname + given name score < 0.85
    if is_common_surname and given_score < 0.85:
        # Allow if initials expand and are compatible
        if not (initials_expand and initials_compatible):
            # Also allow if one set of given names is a subset of the other
            # (same person with varying middle name inclusion)
            given_set1 = set(given1) if given1 else set()
            given_set2 = set(given2) if given2 else set()
            given_is_subset = (given_set1 and given_set2 and
                              (given_set1.issubset(given_set2) or given_set2.issubset(given_set1)))
            if not given_is_subset:
                return {
                    'decision': 'reject',
                    'confidence': 'high',
                    'reason': f"Common surname ({surname1}) but given names differ: {given1} vs {given2} (score={given_score:.2f})",
                    'score': overall_score,
                    'details': details
                }

    # Rule 3: Different district + overall similarity < 0.85
    if dist['different'] and overall_score < 0.85:
        return {
            'decision': 'reject',
            'confidence': 'high',
            'reason': f"Different districts ({district1} vs {district2}) and borderline similarity ({overall_score:.2f})",
            'score': overall_score,
            'details': details
        }

    # Rule 4: Given name score < 0.50 AND no initial match
    # Exception: skip when neither side has full given names (initials-only records)
    has_full_given = bool(given1) or bool(given2)
    if given_score < 0.50 and not initials_expand and has_full_given:
        return {
            'decision': 'reject',
            'confidence': 'high',
            'reason': f"No given name overlap: {given1} vs {given2}",
            'score': overall_score,
            'details': details
        }

    # Rule 5: Initials contradict
    if not initials_compatible:
        return {
            'decision': 'reject',
            'confidence': 'high',
            'reason': "Initials contradict full names",
            'score': overall_score,
            'details': details
        }

    # ========== V4 AUTO-ACCEPT RULES ==========

    # Rule 1: Name reordering + district match/similar
    if is_reordered and dist['same']:
        return {
            'decision': 'accept',
            'confidence': 'high',
            'reason': f"Same names reordered, district {dist['match_type']}",
            'score': overall_score,
            'details': details
        }

    # Rule 2: High surname + (high given OR initials expand) + no district conflict
    if surname_score >= 0.95:
        given_ok = (given_score >= 0.85) or (initials_expand and initials_compatible)
        no_district_conflict = not (dist['different'] and given_score < 0.90)

        if given_ok and no_district_conflict:
            return {
                'decision': 'accept',
                'confidence': 'high',
                'reason': f"Surname match ({surname_score:.2f}), given names OK ({given_score:.2f}), district {dist['match_type']}",
                'score': overall_score,
                'details': details
            }

    # Rule 3: Very high overall similarity
    if overall_score >= 0.95 and initials_compatible:
        return {
            'decision': 'accept',
            'confidence': 'high',
            'reason': f"Very high similarity ({overall_score:.2f})",
            'score': overall_score,
            'details': details
        }

    # Rule 4: Surname exact + given exact match + similar district
    if surname_exact and has_given_exact and dist['same']:
        return {
            'decision': 'accept',
            'confidence': 'high',
            'reason': f"Exact surname and given name match, district {dist['match_type']}",
            'score': overall_score,
            'details': details
        }

    # Rule 5: Initial expansion + compatible + similar district
    if initials_expand and initials_compatible and dist['same']:
        return {
            'decision': 'accept',
            'confidence': 'high',
            'reason': f"Initials expand to full names, district {dist['match_type']}",
            'score': overall_score,
            'details': details
        }

    # Rule 6: Name tokens are a subset match + high surname + same/similar district
    # Handles candidates with varying middle name inclusion across elections
    tokens1 = set(p1['full_names'])
    tokens2 = set(p2['full_names'])
    if tokens1 and tokens2:
        is_token_subset = tokens1.issubset(tokens2) or tokens2.issubset(tokens1)
        if is_token_subset and surname_score >= 0.90 and dist['same']:
            return {
                'decision': 'accept',
                'confidence': 'high',
                'reason': f"Name subset match ({min(len(tokens1),len(tokens2))}/{max(len(tokens1),len(tokens2))} tokens), district {dist['match_type']}",
                'score': overall_score,
                'details': details
            }

    # ========== REVIEW (should be smaller now) ==========

    # Medium confidence cases
    if overall_score >= 0.80 and surname_score >= 0.90:
        return {
            'decision': 'review',
            'confidence': 'medium',
            'reason': f"High similarity ({overall_score:.2f}) but needs verification",
            'score': overall_score,
            'details': details
        }

    # Different district with high similarity
    if dist['different'] and overall_score >= 0.85:
        return {
            'decision': 'review',
            'confidence': 'medium',
            'reason': f"High similarity ({overall_score:.2f}) but different districts",
            'score': overall_score,
            'details': details
        }

    # Low similarity - reject
    if overall_score < 0.65:
        return {
            'decision': 'reject',
            'confidence': 'medium',
            'reason': f"Low similarity ({overall_score:.2f})",
            'score': overall_score,
            'details': details
        }

    # Anything else
    return {
        'decision': 'review',
        'confidence': 'low',
        'reason': f"Unclear: surname={surname_score:.2f}, given={given_score:.2f}, overall={overall_score:.2f}",
        'score': overall_score,
        'details': details
    }


def get_blocking_keys(name: str) -> Set[str]:
    """Generate blocking keys for efficient candidate pair generation."""
    p = preprocess(name)

    if not p['tokens']:
        return set()

    keys = set()

    for fn in p['full_names']:
        if len(fn) >= 2:
            keys.add(fn[:2])
        elif fn:
            keys.add(fn)

    # Also add surname (if identifiable)
    surname, _ = identify_surname(p['full_names'])
    if surname and len(surname) >= 3:
        keys.add(surname[:3])

    if p['all_initials'] and len(p['all_initials']) >= 2:
        keys.add(p['all_initials'][:3])

    sorted_prefix = ''.join(sorted([fn[:2] if len(fn) >= 2 else fn for fn in p['full_names']]))[:4]
    if sorted_prefix:
        keys.add(sorted_prefix)

    return keys


def find_matches_v4(df: pd.DataFrame, year1: int, year2: int,
                    country: str, threshold: float = 0.55) -> List[Dict]:
    """
    Find candidate matches between two years using V4 algorithm.
    """
    df1 = df[df['year'] == year1].reset_index(drop=True)
    df2 = df[df['year'] == year2].reset_index(drop=True)

    if len(df1) == 0 or len(df2) == 0:
        return []

    # Build blocking index
    block_index = defaultdict(list)
    for idx, row in df2.iterrows():
        keys = get_blocking_keys(row['candidate'])
        for key in keys:
            block_index[key].append(idx)

    matches = []
    seen_pairs = set()

    for idx1, row1 in df1.iterrows():
        cand1 = row1['candidate']
        dist1 = str(row1.get('district', ''))
        orig_idx1 = row1.get('orig_idx', idx1)

        keys1 = get_blocking_keys(cand1)
        candidates_to_check = set()
        for key in keys1:
            candidates_to_check.update(block_index.get(key, []))

        # Also check same/similar district candidates
        dist1_clean = clean_district(dist1)
        dist1_base = get_district_base(dist1)
        for idx2, row2 in df2.iterrows():
            dist2_clean = clean_district(str(row2.get('district', '')))
            dist2_base = get_district_base(str(row2.get('district', '')))
            if dist1_clean == dist2_clean or (dist1_base == dist2_base and dist1_base):
                candidates_to_check.add(idx2)

        for idx2 in candidates_to_check:
            row2 = df2.loc[idx2]
            orig_idx2 = row2.get('orig_idx', idx2)

            if (orig_idx1, orig_idx2) in seen_pairs:
                continue

            cand2 = row2['candidate']
            dist2 = str(row2.get('district', ''))

            # Quick pre-filter
            p1 = preprocess(cand1)
            p2 = preprocess(cand2)
            if p1['cleaned'] and p2['cleaned']:
                quick_score = fuzz.token_sort_ratio(p1['cleaned'], p2['cleaned']) / 100
                if quick_score < threshold:
                    continue

            # Full V4 decision
            result = decide_match_v4(cand1, cand2, dist1, dist2, country)

            if result['decision'] in ['accept', 'review']:
                seen_pairs.add((orig_idx1, orig_idx2))
                matches.append({
                    'idx1': orig_idx1,
                    'idx2': orig_idx2,
                    'candidate1': cand1,
                    'candidate2': cand2,
                    'district1': dist1,
                    'district2': dist2,
                    'year1': year1,
                    'year2': year2,
                    'decision': result['decision'],
                    'confidence': result['confidence'],
                    'reason': result['reason'],
                    'score': result['score']
                })

    return matches


def resolve_conflicts_v4(matches: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """Resolve cases where one candidate matches multiple others."""
    if not matches:
        return [], []

    accepts = [m for m in matches if m['decision'] == 'accept']
    reviews = [m for m in matches if m['decision'] == 'review']

    by_idx1 = defaultdict(list)
    for m in accepts:
        by_idx1[m['idx1']].append(m)

    resolved = []
    used_idx2 = set()

    confidence_order = {'high': 2, 'medium': 1, 'low': 0}

    for idx1, group in by_idx1.items():
        group.sort(key=lambda x: (
            -confidence_order.get(x['confidence'], 0),
            -('exact' in x['reason'].lower()),
            -x['score']
        ))

        for m in group:
            if m['idx2'] not in used_idx2:
                resolved.append(m)
                used_idx2.add(m['idx2'])
                break

    return resolved, reviews


def assign_candidate_ids_v4(df: pd.DataFrame, country: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main function to assign candidate IDs using V4 algorithm.
    """
    print(f"\n{'='*60}")
    print(f"Processing: {country} (V4 Algorithm)")
    print(f"{'='*60}")

    df = df.copy()
    df['orig_idx'] = df.index

    years = sorted(df['year'].dropna().unique())
    print(f"Years: {[int(y) for y in years]}")
    print(f"Observations: {len(df):,}")

    # Union-Find
    parent = {i: i for i in df.index}

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    all_matches = []
    all_reviews = []
    total_accepted = 0
    total_reviews = 0

    # Only compare consecutive elections (not all year pairs)
    for i in range(len(years) - 1):
        y1, y2 = int(years[i]), int(years[i + 1])
        print(f"  {y1} -> {y2}...", end=" ", flush=True)

        matches = find_matches_v4(df, y1, y2, country)
        resolved, reviews = resolve_conflicts_v4(matches)

        for m in resolved:
            union(m['idx1'], m['idx2'])

        print(f"accepted: {len(resolved)}, review: {len(reviews)}")
        total_accepted += len(resolved)
        total_reviews += len(reviews)

        all_matches.extend(resolved)
        all_reviews.extend(reviews)

    # Assign candidate IDs
    df['group'] = df.index.map(lambda x: find(x))
    groups = sorted(df['group'].unique())
    group_map = {g: i+1 for i, g in enumerate(groups)}
    df['cID_v4'] = df['group'].map(group_map)

    code = ord(country[0].upper())
    df['cID_v4'] = df['cID_v4'].apply(lambda x: int(f"{code}{x:06d}"))

    df = df.drop(columns=['orig_idx', 'group'])

    # Statistics
    n_unique = df['cID_v4'].nunique()
    repeat_counts = df.groupby('cID_v4').size()
    n_repeat = (repeat_counts > 1).sum()

    print(f"\nResults:")
    print(f"  Total accepted matches: {total_accepted:,}")
    print(f"  Total for review: {total_reviews:,}")
    print(f"  Unique candidate IDs: {n_unique:,}")
    print(f"  Candidates appearing 2+ times: {n_repeat:,}")
    print(f"  Max appearances: {repeat_counts.max()}")

    if all_matches:
        conf_counts = pd.Series([m['confidence'] for m in all_matches]).value_counts()
        print(f"  Accept confidence: {dict(conf_counts)}")

    # Create matches log
    all_log_entries = all_matches + all_reviews
    if all_log_entries:
        matches_log = pd.DataFrame(all_log_entries)
        matches_log = matches_log[[
            'candidate1', 'candidate2', 'year1', 'year2',
            'district1', 'district2', 'decision', 'confidence',
            'reason', 'score'
        ]]
    else:
        matches_log = pd.DataFrame()

    return df, matches_log


def process_validation_countries():
    """Process validation countries with V4 algorithm."""

    print("="*60)
    print("Name Matching Algorithm V4")
    print("="*60)
    print("Key changes from V3:")
    print("  - Surname detection by frequency (not position)")
    print("  - Common surname + different given names = REJECT")
    print("  - Different district + borderline similarity = REJECT")
    print("="*60)

    results = []

    for country in VALIDATION_COUNTRIES:
        clea_file = CLEA_CLEAN_DIR / f"{country}_clea_clean.dta"

        if not clea_file.exists():
            print(f"\nSkipping {country}: file not found")
            continue

        df = pd.read_stata(clea_file)
        df_matched, matches_log = assign_candidate_ids_v4(df, country)

        # Save matched data
        output_file = OUTPUT_DIR / f"{country}_matched_v4.dta"
        df_matched.to_stata(output_file, write_index=False, version=118)

        csv_file = OUTPUT_DIR / f"{country}_matched_v4.csv"
        df_matched.to_csv(csv_file, index=False)

        # Save matches log
        if not matches_log.empty:
            log_file = OUTPUT_DIR / f"{country}_matches_log_v4.csv"
            matches_log.to_csv(log_file, index=False)

            reviews = matches_log[matches_log['decision'] == 'review']
            if not reviews.empty:
                review_file = OUTPUT_DIR / f"{country}_manual_review_v4.csv"
                reviews.to_csv(review_file, index=False)
                print(f"  Saved review file: {review_file.name} ({len(reviews)} cases)")

        print(f"  Saved: {output_file.name}")

        repeat_counts = df_matched.groupby('cID_v4').size()
        n_reviews = len(matches_log[matches_log['decision'] == 'review']) if not matches_log.empty else 0

        results.append({
            'country': country,
            'n_obs': len(df_matched),
            'n_unique_cid': df_matched['cID_v4'].nunique(),
            'n_repeat': (repeat_counts > 1).sum(),
            'max_appearances': repeat_counts.max(),
            'n_reviews': n_reviews
        })

    print(f"\n{'='*60}")
    print("SUMMARY")
    print("="*60)

    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))
    summary_df.to_csv(OUTPUT_DIR / "summary_v4.csv", index=False)

    return summary_df


if __name__ == '__main__':
    process_validation_countries()
