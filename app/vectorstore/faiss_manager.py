import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from app.config.settings import settings

class FAISSManager:
    """
    Manages operational lifecycles for the FAISS vector database instance, 
    handling disk serialization, real-time index loads, and similarity search executions.
    """
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(openai_api_key=settings.OPENAI_API_KEY)
        self.index_path = settings.FAISS_INDEX_PATH

    def _get_index(self) -> FAISS | None:
        """Helper to check and load an existing index snapshot from disk."""
        if os.path.exists(os.path.join(self.index_path, "index.faiss")):
            return FAISS.load_local(
                folder_path=self.index_path, 
                embeddings=self.embeddings, 
                allow_dangerous_deserialization=True # Required for local pickle loading
            )
        return None

    def add_documents(self, documents: list[Document]) -> None:
        """
        Appends new processed chunk documents into the local index matrix 
        and flushes the current index state straight down to disk storage.
        """
        index = self._get_index()
        if index is None:
            # Create a brand new vector store index if none exists yet
            index = FAISS.from_documents(documents, self.embeddings)
        else:
            # Add to the existing database vector store index
            index.add_documents(documents)
        
        # Serialize state persistently to host volumes
        os.makedirs(self.index_path, exist_ok=True)
        index.save_local(self.index_path)

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """
        Executes an L2 Distance similarity retrieval routine against 
        the FAISS index layout, returning the top-K relevant chunks.
        """
        index = self._get_index()
        if index is None:
            return []
        return index.similarity_search(query, k=k)