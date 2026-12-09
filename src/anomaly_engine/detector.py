import json 
from pathlib import Path 
from typing import List, Dict, Any, Optional
from rapidfuzz import process, fuzz, utils

class AnomalyDetector: 
    def __init__(self, db_path: str = "data/reference_db/biomarkers.json"):
        with open(db_path, "r", encoding="utf-8") as f: 
            self.reference_data = json.load(f)

        self.alias_to_entry: Dict[str, dict] = {} 
        for entry in self.reference_data:
            self.alias_to_entry[entry["canonical_name"].lower()] = entry
            for alias in entry.get("aliases", []):
                self.alias_to_entry[alias.lower()] = entry
        self.alias_keys = list(self.alias_to_entry.keys())

    def match_biomarker(self, raw_name:str, threshold: int = 85) -> Optional[dict]: 
        match = process.extractOne(
            raw_name,
            self.alias_keys,
            scorer = fuzz.token_sort_ratio,
            processor= utils.default_process,
            score_cutoff=threshold
        )
        return self.alias_to_entry[match[0]] if match else None 

    def _get_demographic_range(self, entry: dict, age: Optional[int], sex: Optional[str]) -> Optional[dict]: 
        age = age if age is not None else 30 
        sex = (sex or "ALL").upper() 
        for r in entry.get("ranges",[]): 
            if r["sex"] in (sex, "ALL") and r["min_age"] <= age <=r["max_age"]: 
                return r 
        return entry["ranges"][0] if entry.get("ranges") else None 

    def analyze_report(self, parsed_report: dict) -> Dict[str, Any]:
        patient = parsed_report.get("patient", {})
        flagged = [] 
        normal = [] 
        unmapped = [] 

        for item in parsed_report.get("biomarker", []):
            val = item.get("value")
            if val is None:
                continue

            ref_entry = self.match_biomarker(item["raw_name"])
            demo_range = self._get_demographic_range(ref_entry, patient.get("age_year"), patient.get("sex")) if ref_entry else None 

            low = item.get("printed_ref_low") if item.get("printed_ref_low") is not None else(demo_range["low"] if demo_range else None)
            high = item.get("printed_ref_high") if item.get("printed_ref_high") is not None else (demo_range["high"] if demo_range else None)
            extracted_unit = (item.get("unit") or "").strip().lower()
            db_unit = (ref_entry.get("default_unit") or "").strip().lower() if ref_entry else ""
            units_match = bool(extracted_unit and db_unit and extracted_unit == db_unit)

            if low is None and high is None: 
                unmapped.append(item)
                continue
            status = "NORMAL"

            if units_match and demo_range and demo_range.get("critical_low") and val <= demo_range["critical_low"]:
                status = "CRITICAL_LOW"
            elif units_match and demo_range and demo_range.get("critical_high") and val >= demo_range["critical_high"]:
                status = "CRITICAL_HIGH"
            elif low is not None and val < low: 
                status = "LOW"
            elif high is not None and val > high: 
                status = "HIGH"

            record = { 
                "name" : ref_entry["canonical_name"] if ref_entry else item["raw_name"],
                "raw_name": item["raw_name"],
                "value": val,
                "unit": item.get("unit") or (ref_entry["default_unit"] if ref_entry else ""),
                "ref_low": low, 
                "ref_high": high,
                "status": status,
                "context": ref_entry.get("clinical_context") if ref_entry else None  
            }    
            if status == "NORMAL":
                normal.append(record)
            else:
                flagged.append(record)
        return {"patient":patient, "flagged": flagged, "normal": normal, "unmapped": unmapped}
            