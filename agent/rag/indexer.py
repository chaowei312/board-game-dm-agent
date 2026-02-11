"""
Document Indexer
================

Processes and indexes documents into the vector store.
"""

from typing import List, Optional, Dict, Any
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Document:
    """A document to be indexed."""
    text: str
    source: str
    metadata: Dict[str, Any]


class Indexer:
    """
    Indexes documents into the vector store.
    
    Pipeline:
    1. Load documents from raw/
    2. Chunk documents
    3. Embed chunks
    4. Store in vector database
    """
    
    def __init__(
        self,
        embedder: "Embedder",
        vector_store_path: str,
        chunk_size: int = 512,
        chunk_overlap: int = 50
    ):
        self.embedder = embedder
        self.vector_store_path = vector_store_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
    async def index_directory(
        self,
        directory: str,
        game_type: str,
        category: str
    ) -> int:
        """
        Index all documents in a directory.
        
        Args:
            directory: Path to directory containing documents
            game_type: Game system identifier
            category: Content category
            
        Returns:
            Number of chunks indexed
        """
        documents = self._load_documents(directory)
        chunks = self._chunk_documents(documents)
        
        # Add metadata
        for chunk in chunks:
            chunk.metadata["game_type"] = game_type
            chunk.metadata["category"] = category
        
        # Embed and store
        count = await self._embed_and_store(chunks)
        return count
    
    def _load_documents(self, directory: str) -> List[Document]:
        """Load documents from directory."""
        documents = []
        path = Path(directory)
        
        for file_path in path.glob("**/*"):
            if file_path.is_file():
                # TODO: Support different file types (PDF, MD, TXT)
                if file_path.suffix in [".txt", ".md"]:
                    text = file_path.read_text(encoding="utf-8")
                    documents.append(Document(
                        text=text,
                        source=str(file_path),
                        metadata={"filename": file_path.name}
                    ))
        
        return documents
    
    def _chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        chunks = []
        
        for doc in documents:
            text = doc.text
            start = 0
            chunk_idx = 0
            
            while start < len(text):
                end = start + self.chunk_size
                chunk_text = text[start:end]
                
                chunks.append(Document(
                    text=chunk_text,
                    source=doc.source,
                    metadata={
                        **doc.metadata,
                        "chunk_idx": chunk_idx
                    }
                ))
                
                start = end - self.chunk_overlap
                chunk_idx += 1
        
        return chunks
    
    async def _embed_and_store(self, chunks: List[Document]) -> int:
        """Embed chunks and store in vector database."""
        texts = [chunk.text for chunk in chunks]
        embeddings = await self.embedder.embed_batch(texts)
        
        # TODO: Store embeddings in vector database
        
        return len(chunks)

