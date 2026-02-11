"""
RAG Access Control
==================

Enforces information hiding in retrieval to prevent spoilers.
Only current and past section content should be retrievable.
"""

from typing import List, Set, Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class ContentMetadata:
    """Metadata for content filtering."""
    section_id: str
    content_type: str  # "section", "puzzle", "npc", "rule"
    is_hidden: bool = False  # True for solutions, future content
    npc_id: Optional[str] = None  # For NPC-specific content


@dataclass
class FilteredResult:
    """A retrieval result that passed access control."""
    text: str
    score: float
    source: str
    metadata: Dict[str, Any]
    
    @classmethod
    def from_retrieval_result(cls, result, metadata: Dict = None):
        """Create from a RetrievalResult."""
        return cls(
            text=result.text,
            score=result.score,
            source=result.source,
            metadata=metadata or result.metadata,
        )


class AccessController:
    """
    Filters RAG results based on current game state.
    
    Access Rules:
    1. Only visited sections are accessible
    2. Hidden content (solutions) is never accessible via RAG
    3. NPC knowledge is filtered by their knowledge_access list
    4. Future section content is blocked
    
    Usage:
        controller = AccessController()
        controller.update_state(
            current_section="intro",
            visited_sections={"intro"},
            active_npc=None
        )
        
        filtered = controller.filter_results(retrieval_results)
    """
    
    def __init__(self):
        self._current_section: Optional[str] = None
        self._visited_sections: Set[str] = set()
        self._active_npc: Optional[str] = None
        self._npc_knowledge: Dict[str, Set[str]] = {}  # npc_id -> accessible section IDs
    
    def update_state(
        self,
        current_section: str,
        visited_sections: Set[str],
        active_npc: Optional[str] = None,
    ) -> None:
        """
        Update the access control state.
        
        Args:
            current_section: Current section ID
            visited_sections: Set of visited section IDs
            active_npc: Currently active NPC ID (if speaking as NPC)
        """
        self._current_section = current_section
        self._visited_sections = visited_sections.copy()
        self._active_npc = active_npc
    
    def register_npc_knowledge(self, npc_id: str, accessible_sections: List[str]) -> None:
        """Register what sections an NPC has knowledge of."""
        self._npc_knowledge[npc_id] = set(accessible_sections)
    
    def filter_results(
        self,
        results: List[Any],  # List of RetrievalResult
        query_context: Optional[Dict] = None,
    ) -> List[FilteredResult]:
        """
        Filter retrieval results based on access rules.
        
        Args:
            results: List of RetrievalResult from retriever
            query_context: Optional context about the query
            
        Returns:
            Filtered list of accessible results
        """
        filtered = []
        
        for result in results:
            if self._can_access(result):
                filtered.append(FilteredResult.from_retrieval_result(result))
        
        return filtered
    
    def _can_access(self, result: Any) -> bool:
        """Check if a result can be accessed."""
        metadata = getattr(result, 'metadata', {})
        
        # Check section access
        section_id = metadata.get('section_id')
        if section_id and section_id not in self._visited_sections:
            return False
        
        # Check if content is marked as hidden (solutions, spoilers)
        if metadata.get('is_hidden', False):
            return False
        
        # Check content type
        content_type = metadata.get('content_type', 'general')
        
        # Block solution content
        if content_type == 'solution':
            return False
        
        # For NPC content, check knowledge access
        if content_type == 'npc_knowledge' and self._active_npc:
            npc_sections = self._npc_knowledge.get(self._active_npc, set())
            if section_id and section_id not in npc_sections:
                return False
        
        return True
    
    def get_allowed_sections(self) -> Set[str]:
        """Get set of section IDs that can be accessed."""
        return self._visited_sections.copy()
    
    def can_access_content(self, content_metadata: ContentMetadata) -> bool:
        """
        Check if specific content can be accessed.
        
        Args:
            content_metadata: Metadata about the content
            
        Returns:
            True if content is accessible
        """
        # Hidden content is never accessible
        if content_metadata.is_hidden:
            return False
        
        # Check section access
        if content_metadata.section_id not in self._visited_sections:
            return False
        
        # NPC-specific content check
        if content_metadata.npc_id and self._active_npc:
            npc_sections = self._npc_knowledge.get(self._active_npc, set())
            if content_metadata.section_id not in npc_sections:
                return False
        
        return True
    
    def get_accessible_content_filter(self) -> Dict[str, Any]:
        """
        Get a filter dict for use with vector store queries.
        
        Returns:
            Filter dictionary compatible with FAISS/Chroma metadata filtering
        """
        return {
            "section_id": {"$in": list(self._visited_sections)},
            "is_hidden": {"$ne": True},
        }


class ContentClassifier:
    """
    Classifies content for proper access control tagging.
    
    Used when indexing content to set proper metadata.
    """
    
    SOLUTION_KEYWORDS = [
        "solution:", "answer:", "the answer is",
        "solve by", "to solve", "secret:",
    ]
    
    HIDDEN_PATTERNS = [
        "hidden_content",
        "dm_only",
        "spoiler",
    ]
    
    def classify(self, text: str, source_path: str) -> ContentMetadata:
        """
        Classify content and return appropriate metadata.
        
        Args:
            text: The content text
            source_path: Path/identifier of the source
            
        Returns:
            ContentMetadata for access control
        """
        text_lower = text.lower()
        source_lower = source_path.lower()
        
        # Determine section from path
        section_id = self._extract_section_id(source_path)
        
        # Determine content type
        content_type = self._determine_content_type(text, source_path)
        
        # Check if hidden
        is_hidden = self._is_hidden_content(text, source_path)
        
        # Extract NPC ID if applicable
        npc_id = self._extract_npc_id(source_path)
        
        return ContentMetadata(
            section_id=section_id,
            content_type=content_type,
            is_hidden=is_hidden,
            npc_id=npc_id,
        )
    
    def _extract_section_id(self, source_path: str) -> str:
        """Extract section ID from source path."""
        # Assume paths like "sections/intro/..." or "intro.yaml"
        parts = source_path.replace("\\", "/").split("/")
        
        for i, part in enumerate(parts):
            if part == "sections" and i + 1 < len(parts):
                return parts[i + 1].replace(".yaml", "").replace(".yml", "")
        
        # Default to filename without extension
        return parts[-1].split(".")[0] if parts else "unknown"
    
    def _determine_content_type(self, text: str, source_path: str) -> str:
        """Determine the type of content."""
        source_lower = source_path.lower()
        
        if "puzzle" in source_lower:
            if "solution" in source_lower:
                return "solution"
            return "puzzle"
        
        if "npc" in source_lower:
            return "npc_knowledge"
        
        if "rule" in source_lower:
            return "rule"
        
        return "section"
    
    def _is_hidden_content(self, text: str, source_path: str) -> bool:
        """Check if content should be hidden."""
        text_lower = text.lower()
        source_lower = source_path.lower()
        
        # Check for solution keywords
        for keyword in self.SOLUTION_KEYWORDS:
            if keyword in text_lower:
                return True
        
        # Check for hidden patterns in path
        for pattern in self.HIDDEN_PATTERNS:
            if pattern in source_lower:
                return True
        
        return False
    
    def _extract_npc_id(self, source_path: str) -> Optional[str]:
        """Extract NPC ID from source path if applicable."""
        parts = source_path.replace("\\", "/").split("/")
        
        for i, part in enumerate(parts):
            if part == "npcs" and i + 1 < len(parts):
                return parts[i + 1].replace(".yaml", "").replace(".yml", "")
        
        return None

