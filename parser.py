"""
parser.py — Extract IfcElementProxy records from an IFC file.

Returns normalised dicts ready for feature extraction.
All fields default to safe empty values; callers never need to handle None.
"""
from __future__ import annotations
import logging
from typing import Any

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element as ifc_util

log = logging.getLogger(__name__)


def _safe_str(val: Any) -> str:
    return "" if val is None else str(val).strip()


def _get_psets(element) -> dict[str, dict[str, Any]]:
    try:
        return ifc_util.get_psets(element) or {}
    except Exception:
        return {}


def _flatten_psets(psets: dict) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for pset_name, props in psets.items():
        if isinstance(props, dict):
            for k, v in props.items():
                flat[f"{pset_name}.{k}"] = v
    return flat


def _get_type_name(element) -> str:
    try:
        t = ifc_util.get_type(element)
        return _safe_str(getattr(t, "Name", "")) if t else ""
    except Exception:
        return ""


def _get_geometry(element, settings) -> dict[str, float]:
    try:
        shape = ifcopenshell.geom.create_shape(settings, element)
        verts = shape.geometry.verts
        if not verts:
            return {}
        xs, ys, zs = verts[0::3], verts[1::3], verts[2::3]
        dims = sorted([max(xs)-min(xs), max(ys)-min(ys), max(zs)-min(zs)])
        mn, md, mx = dims
        return {
            "geom_min": round(mn, 4),
            "geom_mid": round(md, 4),
            "geom_max": round(mx, 4),
            "geom_vol": round(mn * md * mx, 4),
            "geom_ratio_min_max": round(mn / mx, 4) if mx > 0 else 0.0,
            "geom_ratio_mid_max": round(md / mx, 4) if mx > 0 else 0.0,
        }
    except Exception:
        return {}


def _get_elevation(element) -> float:
    try:
        pl = element.ObjectPlacement
        if pl and hasattr(pl, "RelativePlacement"):
            loc = pl.RelativePlacement.Location
            if loc:
                return float(loc.Coordinates[2])
    except Exception:
        pass
    return 0.0


def _get_proxy_entities(ifc) -> tuple[list, str]:
    """
    IFC4+ commonly uses IfcElementProxy, while IFC2X3 uses
    IfcBuildingElementProxy. Support both so the same CLI works across schemas.
    """
    try:
        proxies = ifc.by_type("IfcElementProxy")
        return proxies, "IfcElementProxy"
    except RuntimeError:
        proxies = ifc.by_type("IfcBuildingElementProxy")
        return proxies, "IfcBuildingElementProxy"


def parse_ifc_proxies(ifc_path: str) -> list[dict]:
    """
    Open an IFC file and return one dict per IfcElementProxy.
    Keys: element_id, name, description, tag, type_name,
          psets, psets_flat, text_combined,
          geom_min/mid/max/vol/ratio_min_max/ratio_mid_max, elevation
    """
    ifc = ifcopenshell.open(ifc_path)

    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    try:
        settings.set(settings.DISABLE_OPENING_SUBTRACTIONS, True)
    except AttributeError:
        pass

    proxies, proxy_type = _get_proxy_entities(ifc)
    log.info("Found %d %s in %s", len(proxies), proxy_type, ifc_path)

    records: list[dict] = []
    for elem in proxies:
        psets      = _get_psets(elem)
        psets_flat = _flatten_psets(psets)
        name       = _safe_str(getattr(elem, "Name", ""))
        desc       = _safe_str(getattr(elem, "Description", ""))
        tag        = _safe_str(getattr(elem, "Tag", ""))
        type_name  = _get_type_name(elem)
        geom       = _get_geometry(elem, settings)
        elevation  = _get_elevation(elem)

        rec = {
            "element_id":    elem.GlobalId,
            "name":          name,
            "description":   desc,
            "tag":           tag,
            "type_name":     type_name,
            "psets":         psets,
            "psets_flat":    psets_flat,
            "text_combined": " | ".join(filter(None, [name, desc, tag, type_name])),
            "elevation":     elevation,
        }
        rec.update(geom)
        records.append(rec)

    return records


def extract_labelled_records(ifc_path: str, target_classes: set[str] | dict[str, str]) -> list[dict]:
    """
    Benchmark helper: extract known-class elements as proxy-like records,
    attaching 'true_class'. Used in train.py to build synthetic ground truth.
    """
    ifc = ifcopenshell.open(ifc_path)
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    if isinstance(target_classes, dict):
        class_map = target_classes
    else:
        class_map = {cls_name: cls_name for cls_name in target_classes}

    records: list[dict] = []
    for cls_name, label_name in class_map.items():
        try:
            elems = ifc.by_type(cls_name)
        except RuntimeError:
            log.debug("Skipping unavailable class %s in schema %s", cls_name, ifc.schema)
            continue
        for elem in elems:
            psets      = _get_psets(elem)
            psets_flat = _flatten_psets(psets)
            name       = _safe_str(getattr(elem, "Name", ""))
            desc       = _safe_str(getattr(elem, "Description", ""))
            tag        = _safe_str(getattr(elem, "Tag", ""))
            type_name  = _get_type_name(elem)
            geom       = _get_geometry(elem, settings)
            elevation  = _get_elevation(elem)

            rec = {
                "element_id":    elem.GlobalId,
                "name":          name,
                "description":   desc,
                "tag":           tag,
                "type_name":     type_name,
                "psets":         psets,
                "psets_flat":    psets_flat,
                "text_combined": " | ".join(filter(None, [name, desc, tag, type_name])),
                "elevation":     elevation,
                "true_class":    label_name,
            }
            rec.update(geom)
            records.append(rec)

    log.info("Extracted %d labelled records from %s", len(records), ifc_path)
    return records
