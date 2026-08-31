from pathlib import Path
import re

import faiss
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ProductionRAG:

    def __init__(
        self,
        pdf_path,
        embedding_model_name="BAAI/bge-base-en-v1.5",
        reranker_model_name="BAAI/bge-reranker-base",
        chunk_size=800,
        chunk_overlap=120,
        dense_k=30,
        bm25_k=30,
        rerank_k=10,
        final_k=5
    ):

        self.pdf_path = Path(pdf_path)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.dense_k = dense_k
        self.bm25_k = bm25_k
        self.rerank_k = rerank_k
        self.final_k = final_k

        self.embedding_model = SentenceTransformer(
            embedding_model_name
        )

        self.reranker = CrossEncoder(
            reranker_model_name
        )

        self.pages = self._load_pdf()

        self.chunks = self._create_chunks()

        self.dense_index = self._build_dense_index()

        self.bm25_index = self._build_bm25_index()


    def _load_pdf(self):

        reader = PdfReader(
            self.pdf_path
        )

        pages = []

        for page_number, pdf_page in enumerate(
            reader.pages,
            start=1
        ):

            text = pdf_page.extract_text()

            if not text:
                continue

            text = self._clean_text(
                text
            )

            if text:
                pages.append({
                    "page_number": page_number,
                    "text": text
                })

        return pages


    @staticmethod
    def _clean_text(text):

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()


    def _create_chunks(self):

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "? ",
                "! ",
                "; ",
                ", ",
                " "
            ]
        )

        chunks = []

        for page in self.pages:

            page_chunks = splitter.split_text(
                page["text"]
            )

            for chunk_number, chunk_text in enumerate(
                page_chunks,
                start=1
            ):

                chunks.append({

                    "id": (
                        f"page_{page['page_number']}"
                        f"_chunk_{chunk_number}"
                    ),

                    "text": chunk_text,

                    "metadata": {

                        "source":
                            self.pdf_path.name,

                        "page":
                            page["page_number"],

                        "chunk":
                            chunk_number
                    }
                })

        return chunks


    def _build_dense_index(self):

        texts = [
            chunk["text"]
            for chunk in self.chunks
        ]

        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        self.embeddings = embeddings

        index = faiss.IndexFlatIP(
            embeddings.shape[1]
        )

        index.add(
            embeddings
        )

        return index


    @staticmethod
    def _tokenize(text):

        return re.findall(
            r"\b\w+\b",
            text.lower()
        )


    def _build_bm25_index(self):

        tokenized_documents = [
            self._tokenize(
                chunk["text"]
            )
            for chunk in self.chunks
        ]

        return BM25Okapi(
            tokenized_documents
        )


    def _dense_search(self, query):

        query_embedding = self.embedding_model.encode(
            query,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        ).reshape(1, -1)

        scores, indices = self.dense_index.search(
            query_embedding,
            self.dense_k
        )

        results = []

        for rank, (score, index_id) in enumerate(
            zip(
                scores[0],
                indices[0]
            ),
            start=1
        ):

            if index_id == -1:
                continue

            results.append({

                "chunk":
                    self.chunks[index_id],

                "rank":
                    rank,

                "score":
                    float(score)
            })

        return results


    def _bm25_search(self, query):

        query_tokens = self._tokenize(
            query
        )

        scores = self.bm25_index.get_scores(
            query_tokens
        )

        ranked_indices = np.argsort(
            scores
        )[::-1][:self.bm25_k]

        results = []

        for rank, index_id in enumerate(
            ranked_indices,
            start=1
        ):

            results.append({

                "chunk":
                    self.chunks[index_id],

                "rank":
                    rank,

                "score":
                    float(scores[index_id])
            })

        return results


    def _rrf_fusion(
        self,
        dense_results,
        bm25_results,
        rrf_k=60
    ):

        fused = {}

        for result in (
            dense_results +
            bm25_results
        ):

            chunk = result["chunk"]

            chunk_id = chunk["id"]

            if chunk_id not in fused:

                fused[chunk_id] = {

                    "chunk":
                        chunk,

                    "rrf_score":
                        0.0
                }

            fused[chunk_id]["rrf_score"] += (
                1 /
                (
                    rrf_k +
                    result["rank"]
                )
            )

        return sorted(
            fused.values(),
            key=lambda x:
                x["rrf_score"],
            reverse=True
        )


    def _rerank(
        self,
        query,
        candidates
    ):

        candidates = candidates[
            :self.rerank_k
        ]

        pairs = [
            [
                query,
                candidate["chunk"]["text"]
            ]
            for candidate in candidates
        ]

        scores = self.reranker.predict(
            pairs
        )

        ranked = sorted(
            zip(
                candidates,
                scores
            ),
            key=lambda x:
                x[1],
            reverse=True
        )

        return [
            {
                "chunk":
                    candidate["chunk"],

                "score":
                    float(score)
            }

            for candidate, score in
            ranked[:self.final_k]
        ]


    def retrieve(self, query):

        dense_results = self._dense_search(
            query
        )

        bm25_results = self._bm25_search(
            query
        )

        fused_results = self._rrf_fusion(
            dense_results,
            bm25_results
        )

        reranked_results = self._rerank(
            query,
            fused_results
        )

        return [
            {
                "id":
                    result["chunk"]["id"],

                "text":
                    result["chunk"]["text"],

                "source":
                    result["chunk"]["metadata"]["source"],

                "page":
                    result["chunk"]["metadata"]["page"],

                "score":
                    result["score"]
            }

            for result in reranked_results
        ]


if __name__ == "__main__":

    rag = ProductionRAG(
        "Lec 1.pdf"
    )

    print(
        f"Pages: {len(rag.pages)}"
    )

    print(
        f"Chunks: {len(rag.chunks)}"
    )

    while True:

        query = input(
            "\nQuestion (type 'exit' to quit): "
        )

        if query.lower() == "exit":
            break

        results = rag.retrieve(
            query
        )

        print(
            "\n========== RETRIEVED EVIDENCE ==========\n"
        )

        for result in results:

            print(
                f"ID: {result['id']}"
            )

            print(
                f"Source: {result['source']}"
            )

            print(
                f"Page: {result['page']}"
            )

            print(
                f"Score: {result['score']:.4f}"
            )

            print(
                f"\n{result['text']}"
            )

            print(
                "\n------------------------------------------"
            )