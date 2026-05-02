import json
import pickle
import numpy as np
from pathlib import Path
from typing import Any
from collections import defaultdict

from tqdm.auto import tqdm


REQUIRED_FIELDS = {"chunk_id", "page", "text"}


class Embedder:
    """Load chunked JSONs, embed with BGE-M3, save per-PDF vector files."""

    def __init__(self, chunks_dir: str, vector_db_dir: str,
                 model_name: str = "BAAI/bge-m3",
                 batch_size: int = 64, overwrite: bool = False):
        self.chunks_dir = Path(chunks_dir)
        self.vector_db_dir = Path(vector_db_dir)
        self.model_name = model_name
        self.batch_size = batch_size
        self.overwrite = overwrite

        self.vector_db_dir.mkdir(parents=True, exist_ok=True)
        self.chunks = []
        self.bge_model = None

    # -- Chunk loading ----------------------------------------------------

    @staticmethod
    def _load_chunks_from_file(filepath: Path) -> list[dict[str, Any]]:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"{filepath.name}: expected top-level object, got {type(data).__name__}")

        metainfo = data.get("metainfo") or {}
        pdf_name = metainfo.get("doc_id")
        if not pdf_name:
            raise ValueError(f"{filepath.name}: metainfo.doc_id missing")

        content = data.get("content") or {}
        chunks = content.get("chunks")
        if not isinstance(chunks, list):
            raise ValueError(f"{filepath.name}: content.chunks missing or not a list")

        for c in chunks:
            c["pdf_name"] = pdf_name
        return chunks

    @staticmethod
    def _validate_chunk(chunk: dict[str, Any]) -> list[str]:
        errors = []
        missing = REQUIRED_FIELDS - set(chunk.keys())
        if missing:
            errors.append(f"Missing fields: {missing}")
        if "page" in chunk and not isinstance(chunk["page"], int):
            errors.append(f"page should be int, got {type(chunk['page']).__name__}")
        return errors

    @staticmethod
    def _extract_ticker_year(pdf_name: str) -> tuple[str, int]:
        parts = pdf_name.split("_")
        if len(parts) < 2:
            raise ValueError(f"Cannot parse pdf_name: {pdf_name!r}")
        return parts[0], int(parts[1])

    def load_chunks(self) -> list[dict[str, Any]]:
        json_files = sorted(self.chunks_dir.glob("*.json"))
        if not json_files:
            print(f"ERROR: No *.json files found in {self.chunks_dir}")
            return []

        print(f"Found {len(json_files)} chunk file(s) in {self.chunks_dir}")

        all_chunks = []
        total_errors = 0

        for filepath in json_files:
            try:
                file_chunks = self._load_chunks_from_file(filepath)
            except (json.JSONDecodeError, ValueError) as e:
                print(f"  SKIP {filepath.name}: {e}")
                continue

            valid_count = 0
            for i, chunk in enumerate(file_chunks):
                errors = self._validate_chunk(chunk)
                if errors:
                    print(f"  WARN {filepath.name}[{i}] chunk_id={chunk.get('chunk_id', '?')}: {errors}")
                    total_errors += 1
                    continue

                try:
                    ticker, year = self._extract_ticker_year(chunk["pdf_name"])
                    chunk["ticker"] = ticker
                    chunk["year"] = year
                except ValueError as e:
                    print(f"  WARN {filepath.name}[{i}]: {e}")
                    total_errors += 1
                    continue

                valid_count += 1
                all_chunks.append(chunk)

            print(f"  {filepath.name}: {valid_count}/{len(file_chunks)} chunks valid")

        print(f"\nTotal chunks loaded: {len(all_chunks)}  |  Errors: {total_errors}")

        if all_chunks:
            pdf_names = set(c["pdf_name"] for c in all_chunks)
            text_lens = [len(c["text"]) for c in all_chunks]
            print(f"Documents: {len(pdf_names)}")
            print(f"Text length (chars): min={min(text_lens)}, max={max(text_lens)}, avg={sum(text_lens)/len(text_lens):.0f}")

        self.chunks = all_chunks
        return all_chunks

    # -- Embedding --------------------------------------------------------

    def _load_model(self):
        if self.bge_model is None:
            from FlagEmbedding import BGEM3FlagModel
            print(f"Loading BGE-M3 model ({self.model_name})...")
            self.bge_model = BGEM3FlagModel(self.model_name, use_fp16=True, device="cuda")
            print("Model loaded on GPU.")

    @staticmethod
    def _build_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
        return {
            "chunk_id": chunk["chunk_id"],
            "pdf_name": chunk["pdf_name"],
            "ticker":   chunk["ticker"],
            "year":     chunk["year"],
            "page":     chunk["page"],
            "text":     chunk["text"],
        }

    def embed_all(self) -> dict:
        if not self.chunks:
            self.load_chunks()
        self._load_model()

        # Group chunks by pdf_name
        pdf_groups: dict[str, list[dict]] = defaultdict(list)
        for c in self.chunks:
            pdf_groups[c["pdf_name"]].append(c)

        print(f"Indexing {len(self.chunks)} chunks across {len(pdf_groups)} PDFs...")
        print(f"  Embed batch size: {self.batch_size}")
        print(f"  Overwrite:        {self.overwrite}")

        created = 0
        skipped = 0

        for pdf_name in tqdm(sorted(pdf_groups.keys()), desc="PDFs"):
            pdf_chunks = pdf_groups[pdf_name]
            meta_path = self.vector_db_dir / f"{pdf_name}_meta.json"
            dense_path = self.vector_db_dir / f"{pdf_name}_dense.npy"
            colbert_path = self.vector_db_dir / f"{pdf_name}_colbert.npz"
            sparse_path = self.vector_db_dir / f"{pdf_name}_sparse.pkl"

            if dense_path.exists() and not self.overwrite:
                skipped += 1
                continue

            # Embed all chunks for this PDF (dense + sparse + ColBERT)
            texts = [c["text"] for c in pdf_chunks]
            all_dense = []
            all_sparse = []
            all_colbert = []

            for batch_start in range(0, len(texts), self.batch_size):
                batch_texts = texts[batch_start : batch_start + self.batch_size]
                output = self.bge_model.encode(
                    batch_texts,
                    return_dense=True,
                    return_sparse=True,
                    return_colbert_vecs=True,
                    batch_size=self.batch_size,
                )
                all_dense.append(output["dense_vecs"])
                all_sparse.extend(output["lexical_weights"])
                all_colbert.extend(output["colbert_vecs"])

            # Stack and L2-normalize dense vectors for cosine similarity
            dense_vecs = np.vstack(all_dense).astype(np.float32)
            norms = np.linalg.norm(dense_vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            dense_vecs = dense_vecs / norms

            # Cast ColBERT vectors to float16 to save disk space
            colbert_f16 = [v.astype(np.float16) for v in all_colbert]

            # Save dense vectors
            np.save(str(dense_path), dense_vecs)

            # Save ColBERT vectors (variable-length per chunk)
            np.savez(str(colbert_path), vecs=np.array(colbert_f16, dtype=object))

            # Save sparse lexical weights
            with open(sparse_path, "wb") as f:
                pickle.dump(all_sparse, f)

            # Save metadata
            metadata = [self._build_metadata(c) for c in pdf_chunks]
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, ensure_ascii=False)

            created += 1
            tqdm.write(f"  {pdf_name}: {len(pdf_chunks)} chunks")

        print(f"\nDone: {created} created, {skipped} skipped (already exist)")
        return {"created": created, "skipped": skipped, "total_chunks": len(self.chunks)}

    # -- Verification -----------------------------------------------------

    def verify(self):
        meta_files = sorted(self.vector_db_dir.glob("*_meta.json"))
        print(f"Indexed PDFs: {len(meta_files)}\n")

        total_vectors = 0
        for meta_fp in meta_files:
            pdf_name = meta_fp.stem.replace("_meta", "")
            dense_path = self.vector_db_dir / f"{pdf_name}_dense.npy"
            colbert_path = self.vector_db_dir / f"{pdf_name}_colbert.npz"
            sparse_path = self.vector_db_dir / f"{pdf_name}_sparse.pkl"

            with open(meta_fp, "r", encoding="utf-8") as f:
                meta = json.load(f)

            dense = np.load(str(dense_path))
            colbert_data = np.load(str(colbert_path), allow_pickle=True)
            colbert_vecs = colbert_data["vecs"]
            with open(sparse_path, "rb") as f:
                sparse = pickle.load(f)

            n = len(meta)
            assert dense.shape[0] == n, f"MISMATCH {pdf_name}: {dense.shape[0]} dense vs {n} metadata"
            assert len(colbert_vecs) == n, f"MISMATCH {pdf_name}: {len(colbert_vecs)} colbert vs {n} metadata"
            assert len(sparse) == n, f"MISMATCH {pdf_name}: {len(sparse)} sparse vs {n} metadata"

            total_vectors += n
            print(f"  {pdf_name}: {n} chunks  dense={dense.shape}  colbert={len(colbert_vecs)}  sparse={len(sparse)}")

        print(f"\nTotal: {total_vectors} chunks across {len(meta_files)} PDFs")
