from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class RestaurantRetriever:
    def __init__(self, chunks_path, cache_dir=None, model_cache=None):
        self.chunks_path = Path(chunks_path)
        self.chunks = pd.read_csv(
            self.chunks_path,
            dtype={"chunk_id": str, "business_id": str, "name": str, "tags": str},
        ).reset_index(drop=True)
        # Tagged_review_chunks.ipynb writes only chunk_id, business_id and text to stay under 100 MB;
        # restaurant name, average stars and tags come from restaurant_tags.csv in the same folder.
        tags_file = self.chunks_path.parent / "restaurant_tags.csv"
        if "name" not in self.chunks.columns and tags_file.is_file():
            restaurants = pd.read_csv(tags_file, dtype={"business_id": str, "name": str, "tags": str})
            restaurants = restaurants[["business_id", "name", "stars", "tags"]].rename(
                columns={"stars": "restaurant_stars"})
            self.chunks = self.chunks.merge(restaurants, on="business_id", how="left", validate="many_to_one")
        if "stars" not in self.chunks.columns:
            self.chunks["stars"] = np.nan   # review star ratings are not stored in the 3-column file
        if "review_text" not in self.chunks.columns:
            parts = self.chunks["text"].str.split(". Review: ", n=1, regex=False)
            self.chunks["review_text"] = parts.str[1].fillna(self.chunks["text"])
        required = {"chunk_id", "business_id", "name", "stars", "tags", "text"}
        if not required.issubset(self.chunks.columns):
            raise ValueError(f"Missing columns: {sorted(required - set(self.chunks.columns))}")
        if self.chunks.empty:
            raise ValueError("The chunks file is empty.")
        if self.chunks[["chunk_id", "business_id", "name", "text"]].isna().any().any():
            raise ValueError("A chunk ID, restaurant ID, name, or review is missing.")
        if self.chunks["chunk_id"].duplicated().any():
            raise ValueError("chunk_id must be unique.")
        if self.chunks["text"].str.strip().eq("").any():
            raise ValueError("A review is empty.")
        self.chunks["tags"] = self.chunks["tags"].fillna("")
        self.restaurant_positions = self.chunks.groupby("business_id", sort=False).indices
        self.cache_dir = Path(cache_dir or self.chunks_path.parent / "retrieval_index")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(4)
        self.model = SentenceTransformer(
            MODEL_NAME, device="cpu", cache_folder=str(model_cache) if model_cache else None
        )
        import faiss

        digest = hashlib.sha256()
        with self.chunks_path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        fingerprint = digest.hexdigest()
        self.config = {
            "source_sha256": fingerprint,
            "rows": len(self.chunks),
            "model": MODEL_NAME,
            "input": "text column as built by Tagged_review_chunks.ipynb: Restaurant: <name>. Tags: <tags>. Review: <raw review>",
            "normalize_embeddings": True,
            "max_sequence_length": self.model.max_seq_length,
        }
        index_file = self.cache_dir / "index.faiss"
        config_file = self.cache_dir / "index_config.json"
        if index_file.exists() and config_file.exists() and json.loads(config_file.read_text()) == self.config:
            self.index = faiss.read_index(str(index_file))
        else:
            self.index = faiss.IndexFlatIP(self.model.get_sentence_embedding_dimension())
            for start in range(0, len(self.chunks), 2048):
                batch = self.chunks.iloc[start:start + 2048]
                texts = batch["text"].tolist()   # already "Restaurant: ... Tags: ... Review: ..."
                vectors = self.model.encode(
                    texts, batch_size=64, normalize_embeddings=True,
                    convert_to_numpy=True, show_progress_bar=False,
                )
                self.index.add(np.ascontiguousarray(vectors, dtype="float32"))
                if start == 0 or (start + 2048) // 20000 > start // 20000 or start + 2048 >= len(self.chunks):
                    print(f"Indexed {min(start + 2048, len(self.chunks)):,}/{len(self.chunks):,} reviews.", flush=True)
            faiss.write_index(self.index, str(index_file))
            config_file.write_text(json.dumps(self.config, indent=2), encoding="utf-8")
        if self.index.ntotal != len(self.chunks):
            raise ValueError("The index and chunks file have different row counts.")

    def retrieve(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Enter a non-empty question.")
        vector = self.model.encode(
            [query.strip()], normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        scores, positions = self.index.search(
            np.ascontiguousarray(vector, dtype="float32"), min(50, self.index.ntotal)
        )
        hits = self.chunks.iloc[positions[0]].copy()
        hits["similarity"] = scores[0]
        ranking = hits.groupby("business_id")["similarity"].max().reset_index()
        ranking = ranking.sort_values(
            ["similarity", "business_id"], ascending=[False, True]
        ).head(5)
        results = []
        for restaurant in ranking.itertuples(index=False):
            restaurant_positions = self.restaurant_positions[restaurant.business_id]
            selected = self.chunks.iloc[restaurant_positions].copy()
            vectors = np.vstack([
                self.index.reconstruct(int(position)) for position in restaurant_positions
            ])
            selected["similarity"] = vectors @ vector[0]
            selected = selected.sort_values(
                ["similarity", "chunk_id"], ascending=[False, True]
            ).head(3)
            first = selected.iloc[0]
            stars = first.get("restaurant_stars", np.nan)
            results.append({
                "business_id": restaurant.business_id,
                "name": first["name"],
                "restaurant_stars": float(stars) if pd.notna(stars) else None,
                "tags": [tag for tag in first["tags"].split(";") if tag],
                "score": float(first["similarity"]),
                "snippets": [
                    {
                        "chunk_id": row.chunk_id,
                        "text": row.text,
                        "review_text": getattr(row, "review_text", row.text),
                        "stars": float(row.stars) if pd.notna(row.stars) else None,
                        "score": float(row.similarity),
                    }
                    for row in selected.itertuples(index=False)
                ],
            })
        return results


_default_retriever = None


def retrieve(query):
    global _default_retriever
    if _default_retriever is None:
        data_dir = Path(__file__).resolve().parent.parent / "data" / "chunks"
        _default_retriever = RestaurantRetriever(
            data_dir / "chunks.csv", model_cache=data_dir / "models"
        )
    return _default_retriever.retrieve(query)
