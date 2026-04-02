"""
rules.py - Deterministic rule engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

CONFIDENCE_THRESHOLD = 0.82


@dataclass
class RuleResult:
    predicted_class: str
    confidence: float
    reason: str


Rule = Callable[[dict, dict], RuleResult | None]


def _text(rec: dict) -> str:
    return str(rec.get("text_combined", "")).lower()


def _r_pset_wall(rec: dict, feat: dict) -> RuleResult | None:
    if not feat.get("ps_pset_wall"):
        return None
    conf, parts = 0.92, ["Pset_WallCommon present"]
    if feat.get("ps_val_load_bearing"):
        conf, parts = 0.96, parts + ["LoadBearing=True"]
    if feat.get("ps_val_is_external"):
        conf = min(conf + 0.02, 0.99)
        parts.append("IsExternal=True")
    return RuleResult("IfcWall", conf, "; ".join(parts))


def _r_pset_slab(rec: dict, feat: dict) -> RuleResult | None:
    if not feat.get("ps_pset_slab"):
        return None
    conf = 0.97 if feat.get("geom_flag_flat") else 0.93
    reason = "Pset_SlabCommon" + ("; flat geometry" if feat.get("geom_flag_flat") else "")
    return RuleResult("IfcSlab", conf, reason)


def _r_pset_beam(rec: dict, feat: dict) -> RuleResult | None:
    if not feat.get("ps_pset_beam"):
        return None
    conf = 0.97 if feat.get("geom_flag_elongated") else 0.93
    reason = "Pset_BeamCommon" + ("; elongated geometry" if feat.get("geom_flag_elongated") else "")
    return RuleResult("IfcBeam", conf, reason)


def _r_pset_column(rec: dict, feat: dict) -> RuleResult | None:
    if not feat.get("ps_pset_column"):
        return None
    conf = 0.97 if feat.get("geom_flag_thin_tall") else 0.93
    reason = "Pset_ColumnCommon" + ("; thin-tall geometry" if feat.get("geom_flag_thin_tall") else "")
    return RuleResult("IfcColumn", conf, reason)


def _r_pset_door(rec: dict, feat: dict) -> RuleResult | None:
    return RuleResult("IfcDoor", 0.95, "Pset_DoorCommon present") if feat.get("ps_pset_door") else None


def _r_pset_window(rec: dict, feat: dict) -> RuleResult | None:
    return RuleResult("IfcWindow", 0.95, "Pset_WindowCommon present") if feat.get("ps_pset_window") else None


def _r_pset_pipe(rec: dict, feat: dict) -> RuleResult | None:
    return RuleResult("IfcPipeSegment", 0.90, "Pset_PipeSegmentCommon present") if feat.get("ps_pset_pipe") else None


def _r_pset_duct(rec: dict, feat: dict) -> RuleResult | None:
    return RuleResult("IfcDuctSegment", 0.90, "Pset_DuctSegmentCommon present") if feat.get("ps_pset_duct") else None


def _r_kw_column_geom(rec: dict, feat: dict) -> RuleResult | None:
    if feat.get("kw_column") and feat.get("geom_flag_thin_tall"):
        return RuleResult("IfcColumn", 0.88, "Keyword 'column/pillar' + thin-tall geometry")
    return None


def _r_kw_beam_geom(rec: dict, feat: dict) -> RuleResult | None:
    if feat.get("kw_beam") and feat.get("geom_flag_elongated"):
        return RuleResult("IfcBeam", 0.88, "Keyword 'beam/girder' + elongated geometry")
    return None


def _r_kw_slab_flat(rec: dict, feat: dict) -> RuleResult | None:
    if feat.get("kw_slab") and feat.get("geom_flag_flat"):
        return RuleResult("IfcSlab", 0.87, "Keyword 'slab/floor' + flat geometry")
    return None


def _r_kw_wall_lb(rec: dict, feat: dict) -> RuleResult | None:
    if "wall based" in _text(rec):
        return None
    if feat.get("kw_wall") and feat.get("ps_val_load_bearing"):
        return RuleResult("IfcWall", 0.89, "Keyword 'wall' + LoadBearing=True")
    return None


def _r_kw_roof_flat(rec: dict, feat: dict) -> RuleResult | None:
    if feat.get("kw_roof") and feat.get("geom_flag_flat"):
        return RuleResult("IfcRoof", 0.86, "Keyword 'roof' + flat geometry")
    return None


def _r_kw_furn(rec: dict, feat: dict) -> RuleResult | None:
    if feat.get("kw_furn"):
        return RuleResult("IfcFurnishingElement", 0.85, "Furniture/furnishing keyword")
    return None


def _r_kw_railing(rec: dict, feat: dict) -> RuleResult | None:
    if feat.get("kw_railing"):
        return RuleResult("IfcRailing", 0.85, "Keyword 'railing/handrail/balustrade'")
    return None


def _r_kw_member(rec: dict, feat: dict) -> RuleResult | None:
    text = _text(rec)
    if "stringer" in text:
        return RuleResult("IfcMember", 0.90, "Keyword 'stringer'")
    if feat.get("kw_member") and feat.get("geom_flag_elongated"):
        return RuleResult("IfcMember", 0.86, "Member/panel keyword + elongated geometry")
    if feat.get("kw_member"):
        return RuleResult("IfcMember", 0.83, "Member/panel keyword")
    return None


def _r_kw_terminal(rec: dict, feat: dict) -> RuleResult | None:
    if feat.get("kw_terminal") or feat.get("kw_hvac"):
        return RuleResult("IfcFlowTerminal", 0.84, "Terminal/HVAC keyword")
    return None


def _r_kw_door(rec: dict, feat: dict) -> RuleResult | None:
    return RuleResult("IfcDoor", 0.85, "Keyword 'door'") if feat.get("kw_door") else None


def _r_kw_window(rec: dict, feat: dict) -> RuleResult | None:
    return RuleResult("IfcWindow", 0.85, "Keyword 'window'") if feat.get("kw_window") else None


def _r_kw_stair(rec: dict, feat: dict) -> RuleResult | None:
    if "stringer" in _text(rec):
        return None
    return RuleResult("IfcStair", 0.84, "Keyword 'stair'") if feat.get("kw_stair") else None


def _r_kw_wall(rec: dict, feat: dict) -> RuleResult | None:
    if "wall based" in _text(rec):
        return None
    return RuleResult("IfcWall", 0.82, "Keyword 'wall'") if feat.get("kw_wall") else None


RULES: list[Rule] = [
    _r_pset_wall,
    _r_pset_slab,
    _r_pset_beam,
    _r_pset_column,
    _r_pset_door,
    _r_pset_window,
    _r_pset_pipe,
    _r_pset_duct,
    _r_kw_column_geom,
    _r_kw_beam_geom,
    _r_kw_slab_flat,
    _r_kw_wall_lb,
    _r_kw_roof_flat,
    _r_kw_furn,
    _r_kw_railing,
    _r_kw_member,
    _r_kw_terminal,
    _r_kw_door,
    _r_kw_window,
    _r_kw_stair,
    _r_kw_wall,
]


def apply_rules(records: list[dict], features_df: pd.DataFrame) -> list[RuleResult | None]:
    feat_rows = features_df.to_dict(orient="records")
    results: list[RuleResult | None] = []

    for rec, feat in zip(records, feat_rows):
        resolved = None
        for rule in RULES:
            candidate = rule(rec, feat)
            if candidate and candidate.confidence >= CONFIDENCE_THRESHOLD:
                resolved = candidate
                break
        results.append(resolved)

    return results
