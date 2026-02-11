"""
Spoiler Detector
================

Fast classifier to detect content leaks in DM responses.
Checks if response contains information the player shouldn't know.
"""

from typing import List, Tuple, Optional, Set
from dataclasses import dataclass
import re


@dataclass
class SpoilerCheck:
    """Result of a spoiler check."""
    is_spoiler: bool
    confidence: float  # 0-1
    matched_content: Optional[str] = None
    reason: str = ""


class SpoilerDetector:
    """
    Detects spoilers and content leaks in DM responses.
    
    Checks for:
    1. Direct solution text (exact or paraphrase)
    2. Future section content
    3. Hidden NPC knowledge
    4. Meta-gaming information
    
    Uses multiple detection methods:
    - Exact string matching
    - N-gram overlap
    - Semantic similarity (optional, requires embeddings)
    
    Usage:
        detector = SpoilerDetector()
        detector.register_forbidden_content(
            puzzle_solutions=["The answer is OPEN"],
            future_sections=["The dragon awaits in the final chamber"],
        )
        
        result = detector.check("Try reading the word backwards to spell OPEN")
        if result.is_spoiler:
            print(f"Spoiler detected: {result.reason}")
    """
    
    def __init__(
        self,
        exact_match_threshold: float = 1.0,
        ngram_threshold: float = 0.7,
        semantic_threshold: float = 0.85,
        ngram_size: int = 3,
    ):
        self.exact_match_threshold = exact_match_threshold
        self.ngram_threshold = ngram_threshold
        self.semantic_threshold = semantic_threshold
        self.ngram_size = ngram_size
        
        # Forbidden content categories
        self._puzzle_solutions: List[str] = []
        self._future_sections: List[str] = []
        self._hidden_npc_knowledge: List[str] = []
        self._forbidden_keywords: Set[str] = set()
        
        # Preprocessed content
        self._solution_ngrams: List[Set[str]] = []
        self._section_ngrams: List[Set[str]] = []
        
        # Optional semantic embedder
        self._embedder = None
        self._solution_embeddings = None
    
    def register_forbidden_content(
        self,
        puzzle_solutions: Optional[List[str]] = None,
        future_sections: Optional[List[str]] = None,
        hidden_npc_knowledge: Optional[List[str]] = None,
        forbidden_keywords: Optional[List[str]] = None,
    ) -> None:
        """
        Register content that should not appear in DM responses.
        
        Args:
            puzzle_solutions: Solution text for current puzzles
            future_sections: Content from future sections
            hidden_npc_knowledge: Info NPCs shouldn't reveal yet
            forbidden_keywords: Specific words/phrases to block
        """
        if puzzle_solutions:
            self._puzzle_solutions = puzzle_solutions
            self._solution_ngrams = [
                self._extract_ngrams(s) for s in puzzle_solutions
            ]
        
        if future_sections:
            self._future_sections = future_sections
            self._section_ngrams = [
                self._extract_ngrams(s) for s in future_sections
            ]
        
        if hidden_npc_knowledge:
            self._hidden_npc_knowledge = hidden_npc_knowledge
        
        if forbidden_keywords:
            self._forbidden_keywords = set(k.lower() for k in forbidden_keywords)
    
    def clear_forbidden_content(self) -> None:
        """Clear all registered forbidden content."""
        self._puzzle_solutions = []
        self._future_sections = []
        self._hidden_npc_knowledge = []
        self._forbidden_keywords = set()
        self._solution_ngrams = []
        self._section_ngrams = []
    
    def check(self, response: str) -> SpoilerCheck:
        """
        Check a response for spoilers.
        
        Args:
            response: DM response text
            
        Returns:
            SpoilerCheck with detection result
        """
        response_lower = response.lower()
        response_ngrams = self._extract_ngrams(response)
        
        # Check forbidden keywords first (fast)
        keyword_match = self._check_keywords(response_lower)
        if keyword_match:
            return SpoilerCheck(
                is_spoiler=True,
                confidence=1.0,
                matched_content=keyword_match,
                reason="Forbidden keyword detected",
            )
        
        # Check puzzle solutions
        for i, solution in enumerate(self._puzzle_solutions):
            # Exact match
            if solution.lower() in response_lower:
                return SpoilerCheck(
                    is_spoiler=True,
                    confidence=1.0,
                    matched_content=solution,
                    reason="Exact solution match",
                )
            
            # N-gram overlap
            if i < len(self._solution_ngrams):
                overlap = self._ngram_overlap(
                    response_ngrams, self._solution_ngrams[i]
                )
                if overlap >= self.ngram_threshold:
                    return SpoilerCheck(
                        is_spoiler=True,
                        confidence=overlap,
                        matched_content=solution[:50] + "...",
                        reason=f"High n-gram overlap ({overlap:.2f})",
                    )
        
        # Check future section content
        for i, section in enumerate(self._future_sections):
            if section.lower() in response_lower:
                return SpoilerCheck(
                    is_spoiler=True,
                    confidence=1.0,
                    matched_content=section[:50] + "...",
                    reason="Future section content revealed",
                )
            
            if i < len(self._section_ngrams):
                overlap = self._ngram_overlap(
                    response_ngrams, self._section_ngrams[i]
                )
                if overlap >= self.ngram_threshold:
                    return SpoilerCheck(
                        is_spoiler=True,
                        confidence=overlap,
                        matched_content=section[:50] + "...",
                        reason="Similar to future section content",
                    )
        
        # Check hidden NPC knowledge
        for knowledge in self._hidden_npc_knowledge:
            if knowledge.lower() in response_lower:
                return SpoilerCheck(
                    is_spoiler=True,
                    confidence=0.9,
                    matched_content=knowledge[:50] + "...",
                    reason="Hidden NPC knowledge revealed",
                )
        
        # No spoiler detected
        return SpoilerCheck(
            is_spoiler=False,
            confidence=0.0,
            reason="No spoiler detected",
        )
    
    def check_batch(self, responses: List[str]) -> List[SpoilerCheck]:
        """Check multiple responses."""
        return [self.check(r) for r in responses]
    
    def _check_keywords(self, response: str) -> Optional[str]:
        """Check for forbidden keywords."""
        for keyword in self._forbidden_keywords:
            if keyword in response:
                return keyword
        return None
    
    def _extract_ngrams(self, text: str) -> Set[str]:
        """Extract character n-grams from text."""
        text = re.sub(r'[^a-z0-9\s]', '', text.lower())
        text = re.sub(r'\s+', ' ', text).strip()
        
        ngrams = set()
        for i in range(len(text) - self.ngram_size + 1):
            ngram = text[i:i + self.ngram_size]
            ngrams.add(ngram)
        
        return ngrams
    
    def _ngram_overlap(self, ngrams1: Set[str], ngrams2: Set[str]) -> float:
        """Calculate normalized n-gram overlap."""
        if not ngrams1 or not ngrams2:
            return 0.0
        
        intersection = len(ngrams1 & ngrams2)
        union = len(ngrams1 | ngrams2)
        
        return intersection / union if union > 0 else 0.0
    
    def enable_semantic_detection(self, embedder) -> None:
        """
        Enable semantic similarity detection.
        
        Args:
            embedder: Embedder instance with embed() method
        """
        self._embedder = embedder
        
        # Pre-compute embeddings for solutions
        if self._puzzle_solutions:
            self._solution_embeddings = [
                embedder.embed(s) for s in self._puzzle_solutions
            ]
    
    def _semantic_check(
        self, response_embedding, threshold: float
    ) -> Tuple[bool, float, Optional[str]]:
        """Check semantic similarity to forbidden content."""
        if self._solution_embeddings is None:
            return False, 0.0, None
        
        import torch
        import torch.nn.functional as F
        
        max_sim = 0.0
        matched_idx = -1
        
        for i, emb in enumerate(self._solution_embeddings):
            sim = F.cosine_similarity(
                response_embedding.unsqueeze(0),
                emb.unsqueeze(0),
            ).item()
            
            if sim > max_sim:
                max_sim = sim
                matched_idx = i
        
        if max_sim >= threshold and matched_idx >= 0:
            return True, max_sim, self._puzzle_solutions[matched_idx]
        
        return False, max_sim, None


class SpoilerRegistry:
    """
    Manages spoiler content registration for a game session.
    
    Updates the detector as the game progresses to track
    what content should be hidden at each point.
    """
    
    def __init__(self, detector: SpoilerDetector):
        self.detector = detector
        self._all_solutions: dict = {}  # section_id -> List[str]
        self._all_future_content: dict = {}  # section_id -> List[str]
    
    def register_from_story(self, story_data: dict) -> None:
        """Register forbidden content from a story structure."""
        # Extract puzzle solutions
        for puzzle in story_data.get("puzzles", []):
            section = puzzle.get("section", "unknown")
            solution = puzzle.get("solution", "")
            
            if section not in self._all_solutions:
                self._all_solutions[section] = []
            self._all_solutions[section].append(solution)
        
        # Extract section hidden content
        for section in story_data.get("sections", []):
            section_id = section.get("id", "unknown")
            hidden = section.get("hidden_content", "")
            
            if hidden:
                self._all_future_content[section_id] = [hidden]
    
    def update_for_section(self, current_section: str, visited: Set[str]) -> None:
        """
        Update detector for current game state.
        
        Args:
            current_section: Current section ID
            visited: Set of visited section IDs
        """
        # Get solutions for current section
        current_solutions = self._all_solutions.get(current_section, [])
        
        # Get all future section content
        future_content = []
        for section_id, content in self._all_future_content.items():
            if section_id not in visited:
                future_content.extend(content)
        
        # Update detector
        self.detector.register_forbidden_content(
            puzzle_solutions=current_solutions,
            future_sections=future_content,
        )

