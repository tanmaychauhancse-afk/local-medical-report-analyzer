import sqlite3
import json 
import os 
from pathlib import Path
from typing import Dict, Any, List, Optional
from rapidfuzz import process, fuzz, utils 
biomarkers_path: str = os.getenv("BIOMARKERS_DB_PATH", "data/reference_db/biomarkers.json")
knowledge_path: str = os.getenv("KNOWLEDGE_DB_PATH", "data/reference_db/clinical_knowledge.json")
class SessionReportDB:
    def __init__(self, biomarkers_path: str = biomarkers_path, knowledge_path: str = knowledge_path):
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_schema()
        self._load_reference_data(biomarkers_path, knowledge_path)

    def _create_schema(self) -> None: 
        self.conn.executescript("""
        CREATE TABLE biomarkers ( 
            loinc_code TEXT PRIMARY KEY,
            panel TEXT,
            canonical_name TEXT UNIQUE NOT NULL,
            default_unit TEXT,
            what_it_does TEXT,
            low_meaning TEXT,
            high_meaning TEXT
        );

        CREATE TABLE biomarkers_aliases (
            alias TEXT PRIMARY KEY,
            canonical_name TEXT NOT NULL,
            FOREIGN KEY (canonical_name) REFERENCES biomarkers(canonical_name)
        );

        CREATE TABLE reference_ranges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            canonical_name TEXT NOT NULL,
            sex TEXT,
            min_age INTEGER,
            max_age INTEGER, 
            low REAL,
            high REAL,
            critical_low REAL,
            critical_high REAL
        );

        CREATE TABLE unmapped_knowledge (
            id TEXT PRIMARY KEY, 
            title TEXT, 
            content TEXT
        ); 

        CREATE TABLE unmapped_tags ( 
            tag TEXT PRIMARY KEY,
            knowledge_id TEXT NOT NULL
        );

        CREATE TABLE pattern_rules ( 
            rule_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            clinical_note TEXT NOT NULL,
            min_matches INTEGER NOT NULL
        );

        CREATE TABLE pattern_conditions ( 
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rule_id TEXT NOT NULL, 
            canonical_name TEXT NOT NULL, 
            required_status TEXT NOT NULL
        );

        CREATE TABLE patient_meta ( 
            id INTEGER PRIMARY KEY CHECK (id=1),
            age_year INTEGER,
            sex TEXT
        );

        CREATE TABLE lab_results ( 
            id INTEGER PRIMARY KEY AUTOINCREMENT, 
            raw_name TEXT NOT NULL,
            canonical_name TEXT, 
            panel TEXT, 
            value REAL, 
            unit TEXT, 
            ref_low REAL, 
            ref_high REAL, 
            status TEXT, 
            clinical_note TEXT)
    """)

    def _load_reference_data(self, biomarkers_path: str, knowledge_path: str ) -> None:
        with open(biomarkers_path, "r", encoding="utf-8") as f: 
            biomarkers = json.load(f)
        for b in biomarkers:
            ctx = b["clinical_context"]
            self.conn.execute(
                "INSERT OR REPLACE INTO biomarkers VALUES (?, ?, ?, ?, ?, ?, ?)",
                (b["loinc_code"], b.get("panel"), b["canonical_name"], b["default_unit"],
                ctx["what_it_does"], ctx["low_meaning"], ctx["high_meaning"])
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO biomarkers_aliases VALUES (? ,?)",
                (b["canonical_name"].lower(), b["canonical_name"])
            )
            for alias in b.get("aliases", []):
                self.conn.execute(
                    "INSERT OR REPLACE INTO biomarkers_aliases VALUES (?, ?)",
                    (alias.lower(), b["canonical_name"])
                )
            for r in b.get("ranges", []):
                self.conn.execute(
                    "INSERT INTO reference_ranges (canonical_name, sex, min_age, max_age, low, high, critical_low, critical_high) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (b["canonical_name"], r["sex"], r["min_age"], r["max_age"],
                    r.get("low"), r.get("high"), r.get("critical_low"), r.get("critical_high"))
                )
        with open(knowledge_path, "r", encoding="utf-8") as f:
            knowledge = json.load(f)

        for entry in knowledge:
            if entry["type"] == "biomarker_info":
                self.conn.execute(
                    "INSERT OR REPLACE INTO unmapped_knowledge VALUES (?, ?, ?)",
                    (entry["id"], entry["title"], entry["content"])
                )
                for tag in entry.get("tags",[]):
                    self.conn.execute(
                        "INSERT OR REPLACE INTO unmapped_tags VALUES (?, ?)",
                        (tag.lower(), entry["id"])
                    )
            elif entry["type"] == "clinical_pattern": 
                tags = entry.get("tags", [])
                min_req = 2 if len(tags) >= 2 else 1 
                self.conn.execute(
                    "INSERT OR REPLACE INTO pattern_rules VALUES (?, ?, ?, ?)",
                    (entry["id"], entry["title"], entry["content"], min_req)
                )
                for tag in tags: 
                    parts = tag.rsplit(" ", 1)
                    if len(parts) == 2: 
                        self.conn.execute(
                            "INSERT INTO pattern_conditions (rule_id, canonical_name, required_status) VALUES (?, ?, ?)",
                            (entry["id"], parts[0],parts[1])
                        )
        self.conn.commit()
        self.alias_keys = [r["alias"] for r in self.conn.execute("SELECT alias FROM biomarkers_aliases").fetchall()]
        self.unmapped_keys = [r["tag"] for r in self.conn.execute("SELECT tag FROM unmapped_tags").fetchall()]

    def _resolve_cannonical(self, raw_name: str, threshold: int = 90) -> Optional[str]:
        match = process.extractOne(
            raw_name, self.alias_keys, 
            scorer=fuzz.token_sort_ratio, 
            processor = utils.default_process,
            score_cutoff=threshold
        )
        if not match: return None 

        row = self.conn.execute("SELECT canonical_name FROM biomarkers_aliases WHERE alias = ?", (match[0], )).fetchone()
        return row["canonical_name"] if row else None 

    def load_extracted_report(self , parsed_report: Dict[str ,Any]) -> None:
        self.conn.execute("DELETE FROM patient_meta")
        self.conn.execute("DELETE FROM lab_results")

        patient = parsed_report.get("patient", {})
        age = patient.get("age_year")
        sex = (patient.get("sex") or "").upper()
        self.conn.execute("INSERT INTO patient_meta VALUES (1, ?, ?)",(age, sex))

        items = parsed_report.get("biomarker") or parsed_report.get("biomarkers") or []
        ABNORMAL_QUALITATIVE = {"positive","reactive","detected","present","abnormal", "high", "+", "++", "+++"}

        for item in items: 
            raw_name = item.get("raw_name")
            val = item.get("value")
            qual = (item.get("qualitative_result") or "").strip()
            if val is None and qual:
                status = "POSITIVE_FINDINGS" if qual.lower() in ABNORMAL_QUALITATIVE else "NORMAL"
                self.conn.execute("""
                INSERT INTO lab_results
                (raw_name, canonical_name, panel, value, unit, status, clinical_note)
                VALUES (?, ?, 'Qualitative/Serology', NULL, ?, ?, ?)""",
                (raw_name, raw_name, qual, status, f"Report indicates {raw_name}: {qual}")
                )
                continue
            if val is None: continue

            canonical = self._resolve_cannonical(raw_name)
            raw_unit = (item.get("unit") or "").strip()
            
            p_low = item.get("printed_ref_low")
            p_high = item.get("printed_ref_high")
            if not canonical:
                backup_unit = raw_unit if raw_unit.lower() != "unit" else ""
                if p_low is not None or p_high is not None: 
                    status = "LOW" if (p_low is not None and val < p_low) else ("HIGH" if (p_high is not None and val > p_high) else "NORMAL")
                    note = f"Outside printed lab reference range ({p_low or ''}-{p_high or ''})." if status != "NORMAL" else ""
                    self.conn.execute(
                        """ INSERT INTO lab_results 
                        (raw_name, canonical_name, panel, value, unit, ref_low, ref_high, status, clinical_note)
                        VALUES (?, ?, 'Lab Panel', ?, ?, ?, ?, ?, ?)""",
                        (raw_name, raw_name, val, item.get("unit") or "", p_low, p_high, status, note)
                    )
                else:
                    self.conn.execute(
                        "INSERT INTO lab_results (raw_name, canonical_name, panel, value, unit, status) VALUES (?, NULL, 'Unmapped', ?, ?, 'UNMAPPED')",
                        (raw_name, val, backup_unit)
                    )
                continue
            bio = self.conn.execute("SELECT * FROM biomarkers WHERE canonical_name = ?", (canonical,)).fetchone()
            clean_unit = raw_unit if (raw_unit and raw_unit.lower() != "unit") else (bio["default_unit"] or "")
            rng = self.conn.execute(
            """ SELECT * FROM reference_ranges
                WHERE canonical_name = ? AND sex IN (?, 'ALL') AND (? IS NULL OR ? BETWEEN min_age AND max_age)
                ORDER BY CASE WHEN sex = ? THEN 0 ELSE 1 END LIMIT 1""",
                (canonical, sex, age, age, sex)
            ).fetchone()

            low = item.get("printed_ref_low") if item.get("printed_ref_low") is not None else (rng["low"] if rng else None)
            high = item.get("printed_ref_high") if item.get("printed_ref_high") is not None else (rng["high"] if rng else None)

            ext_unit = (item.get("unit") or "").strip().lower()
            db_unit = (bio["default_unit"] or "").strip().lower()
            units_match = bool(ext_unit and db_unit and ext_unit == db_unit)

            status = "NORMAL"
            if units_match and rng and rng["critical_low"] is not None and val <= rng["critical_low"]:
                status = "CRITICAL_LOW"
            elif units_match and rng and rng["critical_high"] is not None and val >= rng["critical_high"]:
                status = "CRITICAL_HIGH"
            elif low is not None and val < low: 
                status = "LOW"
            elif high is not None and val > high: 
                status = "HIGH"
            note = ""
            if status != "NORMAL": 
                note = bio["low_meaning"] if "LOW" in status else bio["high_meaning"]

            self.conn.execute(
                """ INSERT INTO lab_results
                    (raw_name, canonical_name, panel, value, unit, ref_low, ref_high, status, clinical_note)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (raw_name, canonical, bio["panel"], val, clean_unit, low, high, status, note)
            )

            
        self.conn.commit()

    def evaluate_sql_patterns(self) -> List[Dict[str, str]]:
        rows = self.conn.execute("""
            SELECT r.title, r.clinical_note
            FROM pattern_rules r
            JOIN pattern_conditions c ON r.rule_id = c.rule_id
            JOIN lab_results lr ON lr.canonical_name = c.canonical_name
            WHERE (c.required_status = 'LOW' AND lr.status IN ('LOW', 'CRITICAL_LOW'))
               OR (C.required_status = 'HIGH' AND lr.status IN ('HIGH', 'CRITICAL_HIGH'))
            GROUP BY r.rule_id
            HAVING COUNT (DISTINCT c.canonical_name) >= r.min_matches
    """).fetchall()
        return [{"pattern_title" : r["title"], "clinical_note": r["clinical_note"]} for r in rows]

    def evaluate_clinical_ratios(self) -> List[Dict[str, str]]:
        vals = { 
            r["canonical_name"]: r["value"]
            for r in self.conn.execute("SELECT canonical_name, value FROM lab_results WHERE canonical_name IS NOT NULL AND VALUE IS NOT NULL").fetchall()
        }
        ratios = [] 

        if "Triglycerides" in vals and vals.get("HDL Cholesterol", 0) > 0: 
            tg_hdl = round(vals["Triglycerides"] / vals["HDL Cholesterol"], 2)
            if tg_hdl > 3.0: 
                ratios.append({
                    "pattern_title" : f"Elevated TG/HDL Ratio ({tg_hdl})",
                    "clinical_note" : "A Triglyceride-to-HDL ratio above 3.0 is an early marker of insulin resistance and small, dense LDL particles."
                })

        if vals.get("Mean Corpuscular Volume (MCV)") and (vals.get("Red Blood Cell Count (RBC)") or 0) > 0:
            mentzer = round(vals["Mean Corpuscular Volume (MCV)"] / vals["Red Blood Cell Count (RBC)"], 1)
            if vals["Mean Corpuscular Volume (MCV)"] < 80:  
                hint = "suggest possible thalassemia trait(< 13)" if mentzer < 13 else "points toward iron deficiency (> 13)"
                ratios.append ({
                    "pattern_title" : f"Mentzer Index ({mentzer})",
                    "clinical_note" : f"Calculated MCV/RBC ratio {hint}; physicians confirm with iron studies or Hb electrophoresis."
                })
        return ratios

    def resolve_unmapped_from_sql(self) -> List[Dict[str, Any]]:
        unmapped_rows = self.conn.execute("SELECT * FROM lab_results WHERE status = 'UNMAPPED'").fetchall()
        resolved = [] 
        for r in unmapped_rows:
            match = process.extractOne(
                r["raw_name"], self.unmapped_keys,
                scorer = fuzz.token_sort_ratio,
                processor=utils.default_process,
                score_cutoff=88
            )
            if match:
                kb = self.conn.execute(
                    "SELECT k.title, k.content FROM unmapped_knowledge k "
                    "JOIN unmapped_tags t ON k.id = t.knowledge_id WHERE t.tag = ?",
                    (match[0],)
                ).fetchone()
                if kb: 
                    resolved.append({
                        "raw_name": r["raw_name"],
                        "value" : r["value"],
                        "unit" : r["unit"],
                        "matched_title": kb["title"],
                        "rag_context": kb["content"]
                    })
        return resolved

    def build_verified_fact_sheet(self, vector_rag_fallback = None) -> Dict[str, Any]:
        patient = dict(self.conn.execute("SELECT age_year, sex FROM patient_meta WHERE id = 1").fetchone() or {})
        flagged = [
            dict(r) for r in self.conn.execute(
                "SELECT canonical_name AS name, raw_name, panel, value, unit, ref_low, ref_high, status, clinical_note "
                "FROM lab_results WHERE status NOT IN ('NORMAL', 'UNMAPPED')"
            ).fetchall()
        ]
        normal = [
            dict(r) for r in self.conn.execute(
                "SELECT canonical_name AS name, raw_name, value, unit FROM lab_results WHERE status = 'NORMAL'"
            ).fetchall()
        ]

        unmapped_enriched = self.resolve_unmapped_from_sql()
        resolved_names = [u["raw_name"] for u in unmapped_enriched]

        if vector_rag_fallback :
            raw_unmapped = [dict(r) for r in self.conn.execute("SELECT raw_name, value, unit FROM lab_results WHERE status = 'UNMAPPED'").fetchall() if r["raw_name"] not in resolved_names] 
            if raw_unmapped:
                unmapped_enriched += vector_rag_fallback.retrieve_unmapped_context(raw_unmapped)

        patterns = self.evaluate_sql_patterns() + self.evaluate_clinical_ratios()

        return {
            "patient" : patient,
            "flagged" : flagged,
            "normal"  : normal,
            "clinical_patterns": patterns,
            "unmapped_enriched" : unmapped_enriched   
        }