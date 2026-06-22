import json
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


class ManualRAGEngine:
    def __init__(
        self,
        manuals_dir="data/manuals",
        index_dir="copilot/vector_db",
        model_name="all-MiniLM-L6-v2",
    ):
        self.manuals_dir = Path(manuals_dir)
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.index_path = self.index_dir / "manuals.faiss"
        self.meta_path = self.index_dir / "manual_chunks.json"

        self.model = SentenceTransformer(model_name)

        self.index = None
        self.chunks = []

        if self.index_path.exists() and self.meta_path.exists():
            self.load_index()

    def load_documents(self):
        documents = []

        for path in self.manuals_dir.glob("*"):
            if path.suffix.lower() == ".pdf":
                text = self._read_pdf(path)
            elif path.suffix.lower() == ".txt":
                text = path.read_text(encoding="utf-8", errors="ignore")
            else:
                continue

            if text.strip():
                documents.append({
                    "source": path.name,
                    "text": text
                })

        return documents

    def _read_pdf(self, path):
        text = ""

        try:
            reader = PdfReader(str(path))
            for page_number, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                text += f"\n\n[PAGE {page_number + 1}]\n{page_text}"
        except Exception as e:
            print(f"Failed to read {path}: {e}")

        return text

    def chunk_documents(self, documents, chunk_size=900, overlap=150):
        chunks = []

        for doc in documents:
            text = " ".join(doc["text"].split())
            start = 0
            chunk_id = 0

            while start < len(text):
                end = start + chunk_size
                chunk_text = text[start:end]

                if len(chunk_text.strip()) > 100:
                    chunks.append({
                        "chunk_id": f"{doc['source']}::chunk_{chunk_id}",
                        "source": doc["source"],
                        "text": chunk_text
                    })

                chunk_id += 1
                start += chunk_size - overlap

        return chunks

    def build_index(self):
        documents = self.load_documents()
        self.chunks = self.chunk_documents(documents)

        if not self.chunks:
            raise ValueError("No manual chunks found. Check data/manuals folder.")

        texts = [chunk["text"] for chunk in self.chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings.astype("float32"))

        faiss.write_index(self.index, str(self.index_path))

        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2, ensure_ascii=False)

        return {
            "documents_loaded": len(documents),
            "chunks_created": len(self.chunks),
            "index_path": str(self.index_path),
            "metadata_path": str(self.meta_path),
        }

    def load_index(self):
        self.index = faiss.read_index(str(self.index_path))

        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

    def retrieve(self, query, top_k=5):
        if self.index is None or not self.chunks:
            self.build_index()

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_embedding, top_k)

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            chunk = self.chunks[idx]

            results.append({
                "score": round(float(score), 4),
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"]
            })

        return results


if __name__ == "__main__":
    rag = ManualRAGEngine()

    print("Building manual RAG index...")
    stats = rag.build_index()
    print(stats)

    query = "pressure instability hydraulic system"
    results = rag.retrieve(query, top_k=3)

    print("\nTop Retrieved Manual Evidence:")
    for i, result in enumerate(results, start=1):
        print("\n" + "=" * 80)
        print(f"Result {i}")
        print("Score:", result["score"])
        print("Source:", result["source"])
        print(result["text"][:700])