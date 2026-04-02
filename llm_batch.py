"""
llm_batch.py — LLM batch classification for the residual tail (Stage 6).

Packs up to BATCH_SIZE elements per prompt → structured JSON response.
Uses Groq chat completions.

Called ONLY for elements that survive all prior tiers. In a typical model
this is ≤1% of elements. A hard cap of 5% × n_total is enforced upstream.
"""
from __future__ import annotations
import json
import os
import textwrap

BATCH_SIZE = 50
FALLBACK_CLASS = "IfcBuildingElementProxy"
FALLBACK_CONF  = 0.35
GROQ_MODEL = "llama-3.3-70b-versatile"

VALID_CLASSES = {
    "IfcWall","IfcColumn","IfcBeam","IfcSlab","IfcDoor","IfcWindow",
    "IfcStair","IfcRoof","IfcRamp","IfcRailing","IfcPipeSegment",
    "IfcDuctSegment","IfcFurnishingElement","IfcCovering","IfcFooting",
    "IfcBuildingElementProxy",
}

SYSTEM_PROMPT = textwrap.dedent("""
    You are a BIM expert. Given a JSON array of IfcElementProxy records,
    assign the most likely IFC semantic class to each and give a confidence (0–1).

    Valid classes: IfcWall, IfcColumn, IfcBeam, IfcSlab, IfcDoor, IfcWindow,
    IfcStair, IfcRoof, IfcRamp, IfcRailing, IfcPipeSegment, IfcDuctSegment,
    IfcFurnishingElement, IfcCovering, IfcFooting, IfcBuildingElementProxy.

    Respond ONLY with a JSON array. Each item:
    {"id":"<element_id>","class":"<IfcXxx>","confidence":0.0,"reason":"<one sentence>"}
""").strip()


def _build_prompt(batch: list[dict]) -> str:
    items = []
    for rec in batch:
        flat = rec.get("psets_flat", {})
        items.append({
            "id":          rec["element_id"],
            "name":        rec.get("name",""),
            "description": rec.get("description",""),
            "type_name":   rec.get("type_name",""),
            "pset_keys":   list(flat.keys())[:20],
            "geom_ratios": {
                "min_max": rec.get("geom_ratio_min_max"),
                "mid_max": rec.get("geom_ratio_mid_max"),
                "max_m":   rec.get("geom_max"),
            },
            "elevation_m": rec.get("elevation"),
        })
    return json.dumps(items, ensure_ascii=False)


def _call_groq(user_msg: str) -> str:
    from groq import Groq

    resp = Groq(api_key=os.environ["GROQ_API_KEY"]).chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0,
        max_tokens=1500,
    )

    return resp.choices[0].message.content or ""


def _parse(raw: str, expected_ids: list[str]) -> dict[str, tuple[str, float, str]]:
    raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
    try:
        items = json.loads(raw)
        if isinstance(items, dict):
            items = next(iter(items.values()))
    except json.JSONDecodeError:
        return {eid: (FALLBACK_CLASS, FALLBACK_CONF, "LLM parse error") for eid in expected_ids}

    out = {}
    for item in (items if isinstance(items, list) else []):
        eid  = item.get("id","")
        cls  = item.get("class", FALLBACK_CLASS)
        conf = float(item.get("confidence", FALLBACK_CONF))
        rsn  = item.get("reason","LLM classification")
        if cls not in VALID_CLASSES:
            cls, conf = FALLBACK_CLASS, FALLBACK_CONF
        out[eid] = (cls, conf, f"LLM: {rsn}")

    for eid in expected_ids:
        if eid not in out:
            out[eid] = (FALLBACK_CLASS, FALLBACK_CONF, "LLM: id missing from response")
    return out


def classify_with_llm(records: list[dict]) -> dict[str, tuple[str, float, str]]:
    """
    Classify records via LLM in batches of BATCH_SIZE.
    Returns {element_id: (class, confidence, reason)}.
    """
    results: dict[str, tuple[str, float, str]] = {}
    for start in range(0, len(records), BATCH_SIZE):
        batch       = records[start:start+BATCH_SIZE]
        eids        = [r["element_id"] for r in batch]
        user_msg    = _build_prompt(batch)
        try:
            raw     = _call_groq(user_msg)
            results.update(_parse(raw, eids))
        except Exception as e:
            for eid in eids:
                results[eid] = (FALLBACK_CLASS, FALLBACK_CONF, f"LLM error: {e}")
    return results
