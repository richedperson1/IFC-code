"""
features.py - Convert parsed proxy records into ML-ready feature vectors.

Four feature families (40 total):
  1. Text keyword flags (12)  - multilingual regex on text_combined
  2. Pset presence flags (14) - which property sets exist
  3. Pset value flags (3)     - LoadBearing=True, IsExternal=True, etc.
  4. Geometry + elevation (11)- bounding-box ratios, derived shape flags

All operations are vectorised over the full record list.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


# 1. Keyword patterns (English + Arabic + French + German + Turkish)
KEYWORD_PATTERNS: dict[str, re.Pattern] = {
    "kw_wall": re.compile(
        r"\b(?:wall|jidar|haet|mur|wand|paret)\b", re.I
    ),
    "kw_column": re.compile(
        r"\b(?:col(?:umn)?|pillar|amud|pilier|stutze|soyle)\b", re.I
    ),
    "kw_beam": re.compile(
        r"\b(?:beam|girder|kamar|poutre|trager|kiris)\b", re.I
    ),
    "kw_slab": re.compile(
        r"\b(?:slab|floor|ceiling|balata|dalle|geschoss)\b", re.I
    ),
    "kw_door": re.compile(
        r"\b(?:door|bab|porte|tur|kapi)\b", re.I
    ),
    "kw_window": re.compile(
        r"\b(?:wind?ow|nafidha|fenetre|fenster|pencere)\b", re.I
    ),
    "kw_pipe": re.compile(
        r"\b(?:pipe|duct|conduit|anbub|tuyau|rohr|boru)\b", re.I
    ),
    "kw_hvac": re.compile(
        r"\b(?:hvac|ahu|fan|coil|diffuser|mukayif|vent|grille)\b", re.I
    ),
    "kw_stair": re.compile(
        r"\b(?:stair|step|daraj|escalier|treppe|merdiven)\b", re.I
    ),
    "kw_ramp": re.compile(
        r"\b(?:ramp|munhadar|rampe|rampa)\b", re.I
    ),
    "kw_roof": re.compile(
        r"\b(?:roof|saqf|toit|dach|cati)\b", re.I
    ),
    "kw_furn": re.compile(
        r"\b(?:furn|chair|desk|bench|cabinet|cupboard|handle|handtag|skap|frys|fridge|freezer|display|lcd|tv|speaker|athath|meuble|mobel|mobilya)\b",
        re.I,
    ),
    "kw_railing": re.compile(
        r"\b(?:railing|handrail|balustrade)\b", re.I
    ),
    "kw_member": re.compile(
        r"\b(?:member|brace|support|frame|panel|solar)\b", re.I
    ),
    "kw_terminal": re.compile(
        r"\b(?:terminal|diffuser|grille|vent|sink|basin|wc|toilet)\b", re.I
    ),
}


# 2. Pset presence flags
PSET_FLAGS: list[tuple[str, str]] = [
    ("Pset_WallCommon", "ps_pset_wall"),
    ("Pset_SlabCommon", "ps_pset_slab"),
    ("Pset_BeamCommon", "ps_pset_beam"),
    ("Pset_ColumnCommon", "ps_pset_column"),
    ("Pset_DoorCommon", "ps_pset_door"),
    ("Pset_WindowCommon", "ps_pset_window"),
    ("Pset_PipeSegment", "ps_pset_pipe"),
    ("Pset_DuctSegment", "ps_pset_duct"),
    ("IsExternal", "ps_is_external"),
    ("LoadBearing", "ps_load_bearing"),
    ("PredefinedType", "ps_has_predefined"),
    ("FireRating", "ps_fire_rating"),
    ("GrossArea", "ps_gross_area"),
    ("NetVolume", "ps_net_volume"),
]


# 3. Geometry thresholds
SLAB_RATIO = 0.15
COLUMN_RATIO = 0.25
BEAM_ASPECT = 4.0


def _apply_keywords(df: pd.DataFrame) -> pd.DataFrame:
    text = df["text_combined"].fillna("").astype(str)
    for flag, pat in KEYWORD_PATTERNS.items():
        df[flag] = text.str.contains(pat, regex=True).astype(np.int8)
    return df


def _apply_pset_flags(df: pd.DataFrame, records: list[dict]) -> pd.DataFrame:
    for key_frag, col in PSET_FLAGS:
        vals = [
            int(any(key_frag.lower() in k.lower() for k in rec.get("psets_flat", {})))
            for rec in records
        ]
        df[col] = np.array(vals, dtype=np.int8)
    return df


def _apply_pset_values(df: pd.DataFrame, records: list[dict]) -> pd.DataFrame:
    lb, ext, pred = [], [], []
    for rec in records:
        flat = rec.get("psets_flat", {})
        lb.append(
            int(
                any(
                    str(v).lower() in ("true", "1", "yes")
                    for k, v in flat.items()
                    if "loadbearing" in k.lower()
                )
            )
        )
        ext.append(
            int(
                any(
                    str(v).lower() in ("true", "1", "yes")
                    for k, v in flat.items()
                    if "isexternal" in k.lower()
                )
            )
        )
        pred.append(
            int(any(v for k, v in flat.items() if "predefinedtype" in k.lower()))
        )
    df["ps_val_load_bearing"] = np.array(lb, dtype=np.int8)
    df["ps_val_is_external"] = np.array(ext, dtype=np.int8)
    df["ps_val_predefined_set"] = np.array(pred, dtype=np.int8)
    return df


def _apply_geometry(df: pd.DataFrame) -> pd.DataFrame:
    for c in [
        "geom_min",
        "geom_mid",
        "geom_max",
        "geom_vol",
        "geom_ratio_min_max",
        "geom_ratio_mid_max",
    ]:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    df["geom_flag_flat"] = (df["geom_ratio_min_max"] < SLAB_RATIO).astype(np.int8)
    df["geom_flag_thin_tall"] = (
        (df["geom_ratio_mid_max"] < COLUMN_RATIO)
        & (df["geom_ratio_min_max"] < COLUMN_RATIO)
    ).astype(np.int8)
    safe_mid = df["geom_mid"].replace(0, np.nan)
    df["geom_flag_elongated"] = (
        (df["geom_max"] / safe_mid).fillna(0) > BEAM_ASPECT
    ).astype(np.int8)
    return df


def _apply_elevation(df: pd.DataFrame) -> pd.DataFrame:
    elev = pd.to_numeric(df["elevation"], errors="coerce").fillna(0.0)
    df["elev_raw"] = elev
    df["elev_bucket"] = (
        pd.cut(elev, bins=[-9999, 0, 4, 12, 9999], labels=[0, 1, 2, 3])
        .astype(float)
        .fillna(1.0)
        .astype(int)
    )
    return df


FEATURE_COLUMNS: list[str] = (
    list(KEYWORD_PATTERNS.keys())
    + [col for _, col in PSET_FLAGS]
    + ["ps_val_load_bearing", "ps_val_is_external", "ps_val_predefined_set"]
    + [
        "geom_min",
        "geom_mid",
        "geom_max",
        "geom_vol",
        "geom_ratio_min_max",
        "geom_ratio_mid_max",
        "geom_flag_flat",
        "geom_flag_thin_tall",
        "geom_flag_elongated",
    ]
    + ["elev_raw", "elev_bucket"]
)


def extract_features(records: list[dict]) -> pd.DataFrame:
    """
    Vectorised feature extraction over all records.
    Returns DataFrame with columns = FEATURE_COLUMNS.
    """
    df = pd.DataFrame(records)
    for col in ["text_combined", "elevation"]:
        if col not in df.columns:
            df[col] = ""

    df = _apply_keywords(df)
    df = _apply_pset_flags(df, records)
    df = _apply_pset_values(df, records)
    df = _apply_geometry(df)
    df = _apply_elevation(df)

    return df[FEATURE_COLUMNS].copy()
