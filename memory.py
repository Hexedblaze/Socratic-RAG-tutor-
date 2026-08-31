import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any

class SocraticMemoryManager:
    """
    Manages semantic storage and retrieval of past conversation turns
    using a local ChromaDB instance.
    """
    def __init__(self, storage_path: str = "./chroma_db"):
        # Initialize persistent local ChromaDB client
        self.client = chromadb.PersistentClient(path=storage_path)

    def _get_collection(self, session_id: str):
        """Fetches or creates a dedicated collection for the given session."""
        return self.client.get_or_create_collection(name=f"session_{session_id}")

    def add_turn(self, session_id: str, turn_index: int, role: str, content: str):
        """
        Stores a single conversation turn into the vector DB.
        """
        collection = self._get_collection(session_id)
        
        doc_id = f"turn_{turn_index}_{role}"
        text_payload = f"{role.upper()}: {content}"
        
        collection.add(
            documents=[text_payload],
            metadatas=[{"role": role, "turn_index": turn_index}],
            ids=[doc_id]
        )

    def search_memory(self, session_id: str, query: str, top_k: int = 3) -> List[str]:
        """
        Searches past turns for semantically relevant snippets.
        Used by the engine when it needs to recall past misconceptions or claims.
        """
        collection = self._get_collection(session_id)
        
        # Guard against searching empty collections
        if collection.count() == 0:
            return []

        results = collection.query(
            query_texts=[query],
            n_results=min(top_k, collection.count())
        )
        
        # Flatten documents list output
        if results and "documents" in results and results["documents"]:
            return results["documents"][0]
        return []

    def clear_session_memory(self, session_id: str):
        """Deletes vector storage for a session when completed."""
        try:
            self.client.delete_collection(name=f"session_{session_id}")
        except Exception:
            pass

if __name__ == "__main__":
    memory = SocraticMemoryManager()
    test_session = "session_test_123"

    # 1. Add some past turns
    memory.add_turn(test_session, turn_index=1, role="user", content="I think binary search needs a sorted list.")
    memory.add_turn(test_session, turn_index=1, role="assistant", content="Why do you think order matters?")
    memory.add_turn(test_session, turn_index=2, role="user", content="Because if it's random, splitting in half doesn't tell us which side the number is on.")

    # 2. Query memory for past user statements about 'sorting'
    search_results = memory.search_memory(test_session, query="What did the user say about sorted lists?")
    
    print("--- Semantic Retrieval Test ---")
    for doc in search_results:
        print(f"Retrieved: {doc}")