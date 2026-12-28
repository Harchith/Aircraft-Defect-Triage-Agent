"""ATA / JASC chapter reference mappings and text-leakage sanitization helpers."""

from __future__ import annotations

import re

ATA_CHAPTERS: dict[str, dict[str, str]] = {
    "21": {"name": "Air Conditioning & Pressurization", "group": "Systems"},
    "24": {"name": "Electrical Power", "group": "Systems"},
    "27": {"name": "Flight Controls", "group": "Systems"},
    "28": {"name": "Fuel", "group": "Systems"},
    "29": {"name": "Hydraulic Power", "group": "Systems"},
    "32": {"name": "Landing Gear", "group": "Systems"},
    "36": {"name": "Pneumatic", "group": "Systems"},
    "49": {"name": "Airborne Auxiliary Power (APU)", "group": "Powerplant"},
    "52": {"name": "Doors", "group": "Structures"},
    "53": {"name": "Fuselage", "group": "Structures"},
    "55": {"name": "Stabilizers", "group": "Structures"},
    "57": {"name": "Wings", "group": "Structures"},
    "71": {"name": "Power Plant", "group": "Powerplant"},
    "72": {"name": "Engine Turbine / Turboprop", "group": "Powerplant"},
    "73": {"name": "Engine Fuel and Control", "group": "Powerplant"},
}

# Keyword heuristics used as lightweight fallback / mock classifier cues
ATA_KEYWORDS: dict[str, tuple[str, ...]] = {
    "24": ("generator", "idg", "bus tie", "circuit breaker", "wiring harness", "chafed wire", "battery", "inverter"),
    "27": ("aileron", "flap", "slat", "spoiler", "rudder", "elevator", "actuator", "flight control", "pcu"),
    "28": ("fuel tank", "fuel boost pump", "fuel valve", "fuel leak", "fuel quantity", "fqis", "crossfeed", "surge tank"),
    "29": ("hydraulic", "skydrol", "edp", "hydraulic pump", "reservoir", "pressure line", "accumulator", "blue system", "green system"),
    "32": ("landing gear", "nose gear", "main gear", "oleo", "strut", "brake", "wheel", "tire", "retract", "shimmy", "torque link"),
    "36": ("bleed air", "duct", "precooler", "pneumatic", "overheat", "bmc", "prv", "isolation valve"),
    "52": ("door", "cargo door", "passenger door", "latch", "seal", "hinge", "slide", "girt bar"),
    "53": ("fuselage", "frame", "stringer", "skin panel", "bulkhead", "belly fairing", "pressure dome", "rivet"),
    "57": ("wing", "wing rib", "spar", "wing box", "wing skin", "pylon attach", "flap track", "winglet", "leading edge"),
    "72": ("turbine", "fan blade", "compressor", "hpt", "lpt", "bearing", "oil chip", "borescope", "combustion", "engine vibration"),
}

_CODE_LEAK_PATTERN = re.compile(
    r"\b(?:ATA|JASC)\s*[-:#]?\s*\d{2,4}\b",
    flags=re.IGNORECASE,
)


def normalize_jasc_to_ata(code: object) -> str:
    """Convert a raw FAA JASC/ATA value (e.g., 5720, '5720', '57') into a 2-digit ATA chapter."""
    if code is None:
        return "00"
    digits = re.sub(r"\D", "", str(code).strip())
    if len(digits) < 2:
        return "00"
    # FAA JASC codes are typically 4 digits (e.g. 5720 -> 57, 0510 -> 05)
    if len(digits) == 3:
        digits = "0" + digits
    return digits[:2]


def get_ata_name(ata_chapter: str) -> str:
    """Return human-readable ATA chapter title."""
    info = ATA_CHAPTERS.get(str(ata_chapter).zfill(2))
    return info["name"] if info else "Unknown / Other System"


def strip_ata_leakage(text: str) -> str:
    """Remove explicit ATA/JASC numeric codes from defect narratives to prevent evaluation leakage."""
    if not text:
        return ""
    cleaned = _CODE_LEAK_PATTERN.sub("[REDACTED_CODE]", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def format_ata_catalog_for_prompt() -> str:
    """Render compact ATA chapter table for LLM system prompts."""
    lines = [f"- ATA {code}: {meta['name']} ({meta['group']})" for code, meta in sorted(ATA_CHAPTERS.items())]
    return "\n".join(lines)
