"""FAA Service Difficulty Reports (SDR) ingestion, cleaning, and realistic synthetic dataset generator.

Supports two modes automatically:
1. Real FAA SDR CSV files placed in `data/raw/*.csv` (downloaded from https://av-info.faa.gov/sdrx/).
2. Built-in realistic synthetic FAA SDR generator (2019-2024) when `data/raw/` has no CSVs,
   so search, DuckDB trend detection, evaluation, and the Streamlit UI work out of the box.
"""

from __future__ import annotations

import logging
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from src.ata_codes import get_ata_name, normalize_jasc_to_ata, strip_ata_leakage

logger = logging.getLogger(__name__)

# Flexible header normalization for official FAA SDR CSV exports
COLUMN_ALIASES: dict[str, list[str]] = {
    "control_number": [
        "control number",
        "control_number",
        "unique control number",
        "c5",
        "sdr_id",
        "id",
    ],
    "difficulty_date": [
        "difficulty date",
        "difficulty_date",
        "date",
        "c25",
        "report date",
    ],
    "jasc_code": [
        "jasc code",
        "jasc_code",
        "ata code",
        "ata_code",
        "jasc",
        "c110",
        "system code",
    ],
    "aircraft_make": [
        "aircraft make",
        "aircraft_make",
        "make",
        "c120",
        "manufacturer",
    ],
    "aircraft_model": [
        "aircraft model",
        "aircraft_model",
        "model",
        "c125",
    ],
    "part_name": [
        "part name",
        "part_name",
        "component",
        "c180",
    ],
    "part_condition": [
        "part condition",
        "part_condition",
        "condition",
        "nature of condition",
        "c210",
    ],
    "description": [
        "discrepancy",
        "description",
        "defect description",
        "text",
        "remarks",
        "narrative",
        "c510",
    ],
}


def _find_matching_column(columns: list[str], candidates: list[str]) -> Optional[str]:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def clean_sdr_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize, deduplicate, parse dates, extract ATA chapters, and sanitize narratives."""
    rename_map: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        matched = _find_matching_column(list(df.columns), aliases)
        if matched:
            rename_map[matched] = canonical

    df = df.rename(columns=rename_map).copy()

    required = ["control_number", "difficulty_date", "jasc_code", "part_name", "description"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"SDR CSV missing required columns after mapping: {missing}. Found: {list(df.columns)}")

    for optional_col, default_val in [
        ("aircraft_make", "UNKNOWN"),
        ("aircraft_model", "UNKNOWN"),
        ("part_condition", "UNSPECIFIED"),
    ]:
        if optional_col not in df.columns:
            df[optional_col] = default_val

    df = df[
        [
            "control_number",
            "difficulty_date",
            "jasc_code",
            "aircraft_make",
            "aircraft_model",
            "part_name",
            "part_condition",
            "description",
        ]
    ].copy()

    # Clean strings
    for col in ["control_number", "jasc_code", "aircraft_make", "aircraft_model", "part_name", "part_condition", "description"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    # Parse dates & drop invalid rows
    parsed_dates = pd.to_datetime(df["difficulty_date"], errors="coerce")
    df = df.loc[parsed_dates.notna()].copy()
    df["difficulty_date"] = parsed_dates.loc[parsed_dates.notna()].dt.strftime("%Y-%m-%d")
    df["year"] = parsed_dates.loc[parsed_dates.notna()].dt.year.astype(int)
    df["quarter"] = parsed_dates.loc[parsed_dates.notna()].dt.to_period("Q").astype(str)

    # Extract 2-digit ATA chapter
    df["ata_chapter"] = df["jasc_code"].apply(normalize_jasc_to_ata)
    df["ata_name"] = df["ata_chapter"].apply(get_ata_name)

    # Remove empty descriptions or invalid ATA codes
    df = df[(df["description"].str.len() >= 15) & (df["ata_chapter"] != "00")].copy()

    # Deduplicate by control_number
    df = df.drop_duplicates(subset=["control_number"], keep="first").reset_index(drop=True)

    # Build leakage-free text column for embedding/search & ML training
    df["clean_description"] = df["description"].apply(strip_ata_leakage)
    df["search_text"] = (
        "Part: "
        + df["part_name"]
        + " | Condition: "
        + df["part_condition"]
        + " | Aircraft: "
        + df["aircraft_model"]
        + " | Defect: "
        + df["clean_description"]
    )
    return df


def generate_synthetic_sdr_dataset(num_records: int = 750, seed: int = 42) -> pd.DataFrame:
    """Generate realistic FAA-style SDR records (2019-2024) with intentional recurrence trends.

    Includes a deliberate 2023-2024 spike in ATA 57 wing rib corrosion near integral fuel tanks
    so trend analysis and recurrence detection demonstrate realistic industrial signal.
    """
    rng = random.Random(seed)

    fleets = [
        ("AIRBUS", "A320-232"),
        ("AIRBUS", "A321-211"),
        ("AIRBUS", "A319-112"),
        ("AIRBUS", "A330-243"),
        ("AIRBUS", "A350-941"),
        ("BOEING", "B737-800"),
        ("BOEING", "B737-900ER"),
        ("BOEING", "B787-9"),
    ]

    templates: list[dict[str, object]] = [
        {
            "jasc": "5720",
            "parts": ["WING RIB", "REAR SPAR WEB", "WING BOX LOWER SKIN", "RIB 12 FLANGE", "CENTER WING BOX RIB"],
            "conditions": ["CORRODED", "CRACKED", "EXFOLIATION", "DELAMINATED"],
            "locations": [
                "near center fuel tank boundary",
                "adjacent to inner wing integral fuel tank access panel",
                "at fastener holes along lower wing rib web near fuel sump",
                "at inboard wing rib bay 4 near moisture drain hole",
                "along rear spar-to-rib attachment angle",
            ],
            "findings": [
                "Surface and intergranular corrosion detected during C-check borescope inspection; sealant breakdown allowed water condensation accumulation.",
                "Pitting corrosion exceeding blend-out limit of 0.015 inch found under degraded polysulfide fillet sealant.",
                "Fatigue crack 0.45 inch radiating from countersunk fastener hole on rib vertical stiffener; NDT eddy current confirmed propagation.",
                "Exfoliation corrosion observed along rib lower chord where protective primer flaked off near fuel tank drainage path.",
            ],
            "weight": 1.4,
        },
        {
            "jasc": "2810",
            "parts": ["FUEL BOOST PUMP", "FUEL QUANTITY PROBE", "CROSSFEED VALVE", "WING TANK SEAL", "SURGE TANK FLOAT VALVE"],
            "conditions": ["LEAKING", "INOPERATIVE", "CORRODED", "CONTAMINATED"],
            "locations": [
                "inside left inner wing fuel tank",
                "at center tank canister mounting flange",
                "in right wing surge tank access bay",
                "along main fuel manifold coupling",
            ],
            "findings": [
                "Active fuel drip rate of 12 drops per minute observed at pump canister O-ring interface during pressure check.",
                "Erratic fuel quantity indication triggered ECAM advisory; microbial contamination and moisture ingress found on probe connector.",
                "Valve actuator failed to reach full closed position during functional test; internal gear wear confirmed.",
                "Deteriorated tank access panel gasket permitted fuel seepage onto lower wing skin during refueling.",
            ],
            "weight": 1.2,
        },
        {
            "jasc": "3240",
            "parts": ["MAIN LANDING GEAR STRUT", "NOSE GEAR TORQUE LINK", "BRAKE ASSEMBLY", "WHEEL SPEED TRANSDUCER", "RETRACT ACTUATOR"],
            "conditions": ["LEAKING", "WORN", "CRACKED", "LOOSE"],
            "locations": [
                "at left main landing gear shock strut lower bearing",
                "on nose landing gear apex pin bushing",
                "at right inboard carbon brake piston housing",
                "on main gear retraction jack rod end",
            ],
            "findings": [
                "Hydraulic fluid weeping past main oleo dynamic seal; chrome sliding tube showed vertical scoring marks.",
                "Excessive play measured at torque link apex bolt exceeding maintenance manual limit; shimmy reported during rollout.",
                "Anti-skid fault message on landing; wiring lead to wheel tachogenerator found chafed against axle clamp.",
                "Hairline crack identified on brake torque plate lug during fluorescent penetrant inspection.",
            ],
            "weight": 1.1,
        },
        {
            "jasc": "2910",
            "parts": ["ENGINE DRIVEN HYDRAULIC PUMP", "HYDRAULIC PRESSURE LINE", "RESERVOIR PRESSURIZATION VALVE", "PTU MANIFOLD"],
            "conditions": ["LEAKING", "CHAFED", "LOW PRESSURE", "OVERHEATED"],
            "locations": [
                "in green hydraulic bay aft of wheel well",
                "at yellow system pump case drain fitting",
                "along blue hydraulic stainless tube clamp near pylon",
                "at hydraulic reservoir sight glass",
            ],
            "findings": [
                "Skydrol mist detected in main wheel well; B-nut on pressure line found under-torqued with damaged flare sleeve.",
                "Hydraulic line chafed 0.008 inch against adjacent adel clamp due to missing rubber cushion insert.",
                "Low system pressure caution illuminated during climb; case drain filter contained metallic debris indicating pump wear.",
                "Internal leakage across relief valve caused elevated fluid temperature and cyclic PTU operation on ground.",
            ],
            "weight": 1.0,
        },
        {
            "jasc": "2750",
            "parts": ["FLAP TRACK ROLLER", "AILERON SERVO CONTROL", "SLAT ACTUATOR", "SPOILER PCU", "ELEVATOR HINGE BEARING"],
            "conditions": ["SEIZED", "WORN", "LEAKING", "BINDING"],
            "locations": [
                "at track 3 outboard trailing edge flap carriage",
                "on right wing aileron dual-body servo actuator",
                "at leading edge slat drive shaft universal joint",
                "on spoiler panel 4 hinge bracket",
            ],
            "findings": [
                "Flap asymmetry caution triggered during approach extension; carriage side-guide roller bearing seized from grease washout.",
                "Minor hydraulic seepage past servo control rod scraper seal exceeded allowable weep threshold.",
                "Slat drive torque tube spline wear caused sluggish slat retraction during scheduled functional check.",
                "Excessive radial play found in hinge spherical bearing during zonal visual inspection.",
            ],
            "weight": 1.0,
        },
        {
            "jasc": "5310",
            "parts": ["FUSELAGE FRAME", "PRESSURE BULKHEAD WEB", "LOWER SKIN PANEL", "STRINGER CLIP", "BELLY FAIRING BRACKET"],
            "conditions": ["CRACKED", "CORRODED", "DENTED", "LOOSE RIVETS"],
            "locations": [
                "at station FR47 aft cargo compartment bilge area",
                "along forward lavatory floor beam and skin lap joint",
                "on rear pressure bulkhead lower radial stiffener",
                "adjacent to potable water service panel",
            ],
            "findings": [
                "Filiform and pitting corrosion found in fuselage bilge under cargo floor panels caused by spilled galley/lavatory fluid.",
                "Eddy current inspection revealed 0.6 inch crack at circumferential lap splice rivet row 3.",
                "Six working rivets with smoking heads identified along lower fuselage stringer shear tie.",
                "Frame web corrosion depth reached 18 percent of nominal thickness requiring structural repair scheme.",
            ],
            "weight": 1.0,
        },
        {
            "jasc": "3610",
            "parts": ["BLEED AIR DUCT", "PRECOOLER EXCHANGER", "PRESSURE REGULATING VALVE", "BLEED MONITORING SENSOR"],
            "conditions": ["CRACKED", "LEAKING", "OVERHEAT", "FAILED"],
            "locations": [
                "inside left engine pylon bleed ducting",
                "at wing anti-ice piccolo tube supply manifold",
                "on high-pressure bleed valve pneumatic sense line",
                "at precooler outlet temperature sensor boss",
            ],
            "findings": [
                "Bleed loop overheat warning triggered in cruise; bellows expansion joint cracked at weld seam leaking hot bleed air.",
                "Sense line union cracked from vibration fatigue causing bleed valve to fail closed during takeoff roll.",
                "Precooler core fouling reduced cooling efficiency and triggered high bleed temperature ECAM fault.",
                "Duct V-band clamp found loose with soot evidence along thermal insulation blanket.",
            ],
            "weight": 0.9,
        },
        {
            "jasc": "2420",
            "parts": ["IDG GENERATOR", "WIRING HARNESS", "BUS TIE CONTACTOR", "CIRCUIT BREAKER PANEL"],
            "conditions": ["CHAFED", "SHORTED", "OVERHEATED", "OPEN CIRCUIT"],
            "locations": [
                "in avionics bay rack 80VU feedthrough",
                "along engine pylon feeder cable bundle",
                "at main AC electrical distribution box",
                "near galley power feeder conduit",
            ],
            "findings": [
                "Insulation chafing exposed copper conductor on feeder wire bundle rubbing against aluminum lightening hole.",
                "IDG oil temperature rise and low oil pressure warning; internal scavenge screen showed brass particles.",
                "Intermittent bus tie transfer fault traced to corroded pin contact in circular cannon plug.",
                "Thermal discoloration observed on terminal lug due to loose jam nut increasing contact resistance.",
            ],
            "weight": 0.9,
        },
        {
            "jasc": "5230",
            "parts": ["CARGO DOOR LATCH", "PASSENGER DOOR SEAL", "DOOR HINGE ARM", "PROXIMITY SENSOR"],
            "conditions": ["MISALIGNED", "TORN", "CORRODED", "INOPERATIVE"],
            "locations": [
                "at forward cargo door hook mechanism",
                "on L1 passenger entry door perimeter seal",
                "at aft cargo door hydraulic actuator mount",
                "on emergency overwing exit microswitch",
            ],
            "findings": [
                "Cargo door unlocked caution persisted after closure; proximity target gap exceeded rigging tolerance.",
                "Torn silicone pressure seal caused audible cabin air whistle above FL280.",
                "Corrosion buildup on door stop fitting prevented smooth latching without excessive handle force.",
                "Broken return spring inside latch assembly detected during daily turnaround check.",
            ],
            "weight": 0.8,
        },
        {
            "jasc": "7230",
            "parts": ["HIGH PRESSURE TURBINE BLADE", "FAN BLADE DOVETAIL", "NO. 3 BEARING SEAL", "IGNITER PLUG"],
            "conditions": ["ERODED", "CRACKED", "OIL LEAK", "VIBRATION"],
            "locations": [
                "in stage 1 HPT rotor assembly",
                "at engine accessory gearbox magnetic chip detector",
                "on fan rotor blade leading edge titanium sheath",
                "at combustion chamber outer case borescope port",
            ],
            "findings": [
                "Scheduled borescope inspection revealed trailing edge thermal barrier coating spallation and tip rub on three HPT blades.",
                "Elevated N2 vibration trend noted over last 15 cycles; fan blade root lubrication degraded.",
                "Fine ferrous fuzz found on master magnetic chip detector accompanied by slight oil consumption increase.",
                "Crack found on igniter lead flexible conduit shielding from high-frequency acoustic vibration.",
            ],
            "weight": 0.9,
        },
    ]

    weights = [float(t["weight"]) for t in templates]
    rows: list[dict[str, object]] = []
    start_date = date(2019, 1, 1)
    end_date = date(2024, 12, 20)
    total_days = (end_date - start_date).days

    for idx in range(1, num_records + 1):
        # Inject realistic upward trend in ATA 57 wing rib corrosion in 2023-2024
        if idx <= int(num_records * 0.08):
            tpl = templates[0]  # ATA 57
            yr = rng.choices([2023, 2024], weights=[0.4, 0.6])[0]
            day_offset = rng.randint(0, 350)
            rep_date = date(yr, 1, 1) + timedelta(days=day_offset)
            part = rng.choice(["WING RIB", "RIB 12 FLANGE", "CENTER WING BOX RIB"])
            condition = "CORRODED"
            location = rng.choice(tpl["locations"][:3])  # type: ignore[index]
            finding = rng.choice(tpl["findings"][:2])  # type: ignore[index]
        else:
            tpl = rng.choices(templates, weights=weights, k=1)[0]
            rep_date = start_date + timedelta(days=rng.randint(0, total_days))
            part = rng.choice(tpl["parts"])  # type: ignore[arg-type]
            condition = rng.choice(tpl["conditions"])  # type: ignore[arg-type]
            location = rng.choice(tpl["locations"])  # type: ignore[arg-type]
            finding = rng.choice(tpl["findings"])  # type: ignore[arg-type]

        make, model = rng.choice(fleets)
        desc = f"{part.title()} found {condition.lower()} {location}. {finding}"
        rows.append(
            {
                "control_number": f"SDR-{rep_date.year}-{idx:05d}",
                "difficulty_date": rep_date.isoformat(),
                "jasc_code": tpl["jasc"],
                "aircraft_make": make,
                "aircraft_model": model,
                "part_name": part,
                "part_condition": condition,
                "description": desc,
            }
        )

    raw_df = pd.DataFrame(rows)
    return clean_sdr_dataframe(raw_df)


def load_or_generate_sdr_data(raw_dir: Path, processed_dir: Path, synthetic_rows: int = 750) -> pd.DataFrame:
    """Load and clean all real FAA CSV files in `raw_dir`, or generate synthetic data if none exist."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(raw_dir.glob("*.csv"))
    if csv_files:
        logger.info("Found %d raw FAA SDR CSV file(s) in %s", len(csv_files), raw_dir)
        frames = [pd.read_csv(f, low_memory=False) for f in csv_files]
        combined = pd.concat(frames, ignore_index=True)
        cleaned = clean_sdr_dataframe(combined)
    else:
        logger.info("No raw FAA SDR CSVs in %s; generating %d synthetic FAA-style SDR records.", raw_dir, synthetic_rows)
        cleaned = generate_synthetic_sdr_dataset(num_records=synthetic_rows)

    parquet_path = processed_dir / "sdr_clean.parquet"
    cleaned.to_parquet(parquet_path, index=False)
    logger.info("Saved %d cleaned SDR records to %s", len(cleaned), parquet_path)
    return cleaned
