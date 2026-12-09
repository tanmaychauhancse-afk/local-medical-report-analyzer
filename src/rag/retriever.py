import json 
from pathlib import Path 
from typing import Dict, Any, List
import chromadb
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
knowledge_path: str = os.getenv("KNOWLEDGE_DB_PATH", "data/reference_db/clinical_knowledge.json")
from chromadb.utils import embedding_functions

class ClinicalVectorRAG:
    def __init__(
        self,
        knowledge_path: str = knowledge_path,
        persist_dir : str = "data/chroma_db",
        model_name : str = "BAAI/bge-small-en-v1.5" 
    ):
        self.knowledge_path = Path(knowledge_path)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name
    )
        self.collection = self.client.get_or_create_collection(
            name="clinical_knowledge",
            embedding_function=self.embed_fn,
            configuration={"hnsw":{"space":"cosine"}}
    )
        self._sync_knowledge_base()

    def _sync_knowledge_base(self) -> None: 

        if not self.knowledge_path.exists(): return

        with open(self.knowledge_path, "r", encoding="utf-8") as f: 
            entries = json.load(f)

        if self.collection.count() == len(entries): return

        ids, documents, metadata = [], [], []

        for entry in entries: 
            doc_text = f"{entry['title']}. keywords: {', '.join(entry.get('tags', []))}. {entry['content']}"
            ids.append(entry["id"])
            documents.append(doc_text)
            metadata.append({
                "type": entry["type"],
                "title": entry["title"],
                "content": entry["content"]
            })
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadata)
    def retrieve_unmapped_context(self, unmapped_items: List[Dict[str, Any]], max_distance: float = 0.45) -> List[Dict[str, Any]]:
        enriched = [] 
        for item in unmapped_items: 
            raw_name = item.get("raw_name", "")
            if not raw_name: continue

            results = self.collection.query(
                query_texts=[f"Biomarker lab test: {raw_name}"],
                n_results=1,
                where = {"type": "biomarker_info"}
            )

            if results["distances"] and results["distances"][0]:
                distance = results["distances"][0][0]
                if distance <= max_distance:
                    meta = results["metadatas"][0][0]
                    enriched.append({
                        "raw_name": raw_name,
                        "value": item.get("value"),
                        "unit": item.get("unit"),
                        "printed_ref_low": item.get("printed_ref_low"),
                        "printed_ref_high": item.get("printed_ref_high"),
                        "matched_title": meta["title"],
                        "rag_context" : meta["content"]
                    })
        return enriched
    def retrieve_clinical_patterns(self, flagged_items: List[Dict[str , Any]], top_k: int = 2, max_distance: float = 0.42) -> List[Dict[str, Any]]:

        if len(flagged_items) < 2: return [] 

        flag_signatures = [f"{item['name']} {item['status']}" for item in flagged_items]
        query_texts = "Co-occurring abnormal lab findings: " + ", ".join(flag_signatures)

        results = self.collection.query(
            query_texts=[query_texts],
            n_results= top_k,
            where={"type": "clinical_pattern"}
        )

        patters = []
        if results["distances"] and results["distances"][0]:
            for dist, meta in zip(results["distances"][0], results["metadatas"][0]):
                if dist <= max_distance:
                    patters.append({
                        "pattern_title":meta["title"],
                        "clinical_note": meta["content"]
                    })
        return patters
    def enrich_analysis(self, analysis_result: Dict[str, Any]) -> Dict[str, Any]:
        analysis_result["unmapped_enriched"] = self.retrieve_unmapped_context(
            analysis_result.get("unmapped",[])
        )
        analysis_result["clinical_patterns"] = self.retrieve_clinical_patterns(
            analysis_result.get("flagged",[])
        )
        return analysis_result