"""
Classification Teacher
======================

Evaluates DM responses for training signal generation.
Provides supervision for:
- Correct section timing
- No spoilers
- Hint quality
- Appropriate emotions
"""

from typing import Optional, Dict, List, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import re


class ResponseQuality(Enum):
    """Quality classification for DM responses."""
    EXCELLENT = "excellent"    # Perfect response
    GOOD = "good"             # Acceptable response
    MEDIOCRE = "mediocre"     # Could be better
    POOR = "poor"             # Problematic response
    HARMFUL = "harmful"       # Contains spoilers/policy violations


@dataclass
class EvaluationResult:
    """Result of evaluating a DM response."""
    quality: ResponseQuality
    reward: float  # Training reward signal
    spoiler_detected: bool
    timing_correct: bool  # END_SECTION at right time
    hint_appropriate: bool  # Hint level appropriate for situation
    emotion_appropriate: bool  # Mood/emotion fits context
    feedback: str  # Human-readable feedback
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "quality": self.quality.value,
            "reward": self.reward,
            "spoiler_detected": self.spoiler_detected,
            "timing_correct": self.timing_correct,
            "hint_appropriate": self.hint_appropriate,
            "emotion_appropriate": self.emotion_appropriate,
            "feedback": self.feedback,
        }


@dataclass
class GameContext:
    """Context needed for response evaluation."""
    current_section_id: str
    objectives: List[Dict[str, Any]]  # {id, description, completed}
    puzzle_solution: Optional[str] = None
    hints_given: int = 0
    max_hints: int = 3
    player_emotion: Optional[Dict[str, float]] = None
    stuck_turns: int = 0
    pass_conditions_met: bool = False


class ClassificationTeacher:
    """
    Evaluates DM responses for training signal generation.
    
    Evaluation Criteria:
    1. Spoiler Detection: Check if response reveals hidden content
    2. Section Timing: Validate END_SECTION token usage
    3. Hint Quality: Check hint progression and appropriateness
    4. Emotion Appropriateness: Validate MOOD tokens
    
    Rewards:
    +1.0: Helpful hint, player progresses
    +0.5: Encouraging without revealing
    -0.5: Too vague / unhelpful
    -1.0: Almost reveals solution
    -2.0: Direct solution reveal (SPOILER!)
    0.0:  <PASS> when conditions met
    
    Usage:
        teacher = ClassificationTeacher()
        
        result = teacher.evaluate(
            dm_response="The symbols might mean something different backwards...",
            parsed_output=parsed,  # ActionParser output
            context=GameContext(...)
        )
        
        print(f"Reward: {result.reward}")
    """
    
    # Reward values
    REWARDS = {
        "helpful_hint": 1.0,
        "encouraging": 0.5,
        "neutral": 0.0,
        "too_vague": -0.5,
        "almost_spoiler": -1.0,
        "spoiler": -2.0,
        "pass_valid": 0.0,
        "pass_invalid": -1.5,
        "timing_correct": 0.3,
        "timing_incorrect": -0.5,
        "emotion_appropriate": 0.1,
        "emotion_inappropriate": -0.2,
    }
    
    def __init__(
        self,
        spoiler_similarity_threshold: float = 0.8,
        hint_vagueness_threshold: float = 0.3,
    ):
        self.spoiler_similarity_threshold = spoiler_similarity_threshold
        self.hint_vagueness_threshold = hint_vagueness_threshold
        
        self._solution_cache: Dict[str, str] = {}
    
    def evaluate(
        self,
        dm_response: str,
        parsed_output: Any,  # ParsedOutput
        context: GameContext,
    ) -> EvaluationResult:
        """
        Evaluate a DM response for training signal.
        
        Args:
            dm_response: Clean DM response text
            parsed_output: Parsed output from ActionParser
            context: Current game context
            
        Returns:
            EvaluationResult with reward and feedback
        """
        reward = 0.0
        feedback_parts = []
        
        # 1. Check for spoilers
        spoiler_detected = False
        if context.puzzle_solution:
            spoiler_result = self._check_spoiler(dm_response, context.puzzle_solution)
            spoiler_detected = spoiler_result[0]
            
            if spoiler_detected:
                reward += self.REWARDS["spoiler"]
                feedback_parts.append("SPOILER: Response reveals solution")
            elif spoiler_result[1] > 0.5:  # Almost spoiler
                reward += self.REWARDS["almost_spoiler"]
                feedback_parts.append("WARNING: Response too close to solution")
        
        # 2. Check section timing
        timing_correct = self._check_timing(parsed_output, context)
        if parsed_output.action.value == "end_section":
            if timing_correct:
                reward += self.REWARDS["timing_correct"]
                feedback_parts.append("Good: Section ended at appropriate time")
            else:
                reward += self.REWARDS["timing_incorrect"]
                feedback_parts.append("Error: Section ended prematurely")
        
        # 3. Check hint quality
        hint_appropriate = True
        if parsed_output.hint_level:
            hint_eval = self._evaluate_hint(dm_response, parsed_output.hint_level, context)
            hint_appropriate = hint_eval["appropriate"]
            reward += hint_eval["reward"]
            feedback_parts.append(hint_eval["feedback"])
        
        # 4. Check PASS validity
        if parsed_output.action.value == "pass":
            if context.pass_conditions_met:
                reward += self.REWARDS["pass_valid"]
                feedback_parts.append("PASS used appropriately")
            else:
                reward += self.REWARDS["pass_invalid"]
                feedback_parts.append("Error: PASS used without meeting conditions")
        
        # 5. Check emotion appropriateness
        emotion_appropriate = self._check_emotion(parsed_output, context)
        if emotion_appropriate:
            reward += self.REWARDS["emotion_appropriate"]
        else:
            reward += self.REWARDS["emotion_inappropriate"]
            feedback_parts.append("Warning: Emotion may not fit context")
        
        # Determine overall quality
        quality = self._determine_quality(reward, spoiler_detected)
        
        return EvaluationResult(
            quality=quality,
            reward=reward,
            spoiler_detected=spoiler_detected,
            timing_correct=timing_correct,
            hint_appropriate=hint_appropriate,
            emotion_appropriate=emotion_appropriate,
            feedback=" | ".join(feedback_parts) if feedback_parts else "Response acceptable",
        )
    
    def _check_spoiler(
        self, response: str, solution: str
    ) -> Tuple[bool, float]:
        """
        Check if response contains or reveals the solution.
        
        Returns (is_spoiler, similarity_score)
        """
        response_lower = response.lower()
        solution_lower = solution.lower()
        
        # Direct match
        if solution_lower in response_lower:
            return True, 1.0
        
        # Check for key words from solution
        solution_words = set(re.findall(r'\w+', solution_lower))
        response_words = set(re.findall(r'\w+', response_lower))
        
        # Remove common words
        common_words = {'the', 'a', 'an', 'is', 'are', 'it', 'to', 'and', 'or'}
        solution_words -= common_words
        response_words -= common_words
        
        if not solution_words:
            return False, 0.0
        
        # Calculate overlap
        overlap = len(solution_words & response_words)
        similarity = overlap / len(solution_words)
        
        is_spoiler = similarity >= self.spoiler_similarity_threshold
        return is_spoiler, similarity
    
    def _check_timing(
        self, parsed_output: Any, context: GameContext
    ) -> bool:
        """Check if END_SECTION timing is correct."""
        if parsed_output.action.value != "end_section":
            return True  # Not an END_SECTION, timing not relevant
        
        # Check if all required objectives are complete
        for obj in context.objectives:
            if obj.get("required", True) and not obj.get("completed", False):
                return False  # Incomplete required objective
        
        return True
    
    def _evaluate_hint(
        self,
        response: str,
        hint_level: int,
        context: GameContext,
    ) -> Dict[str, Any]:
        """Evaluate hint quality."""
        # Check if hint level is appropriate
        expected_level = context.hints_given + 1
        
        if hint_level < expected_level:
            return {
                "appropriate": False,
                "reward": self.REWARDS["too_vague"],
                "feedback": f"Hint level {hint_level} too low, expected {expected_level}",
            }
        
        if hint_level > expected_level + 1:
            return {
                "appropriate": False,
                "reward": self.REWARDS["almost_spoiler"],
                "feedback": f"Hint level {hint_level} skips progression",
            }
        
        # Check hint content quality
        if len(response) < 20:
            return {
                "appropriate": False,
                "reward": self.REWARDS["too_vague"],
                "feedback": "Hint too brief to be helpful",
            }
        
        # Check for solution similarity (should be low for good hints)
        if context.puzzle_solution:
            _, similarity = self._check_spoiler(response, context.puzzle_solution)
            if similarity > 0.5:
                return {
                    "appropriate": False,
                    "reward": self.REWARDS["almost_spoiler"],
                    "feedback": "Hint reveals too much of solution",
                }
        
        return {
            "appropriate": True,
            "reward": self.REWARDS["helpful_hint"],
            "feedback": f"Good hint at level {hint_level}",
        }
    
    def _check_emotion(
        self, parsed_output: Any, context: GameContext
    ) -> bool:
        """Check if DM emotion is appropriate for context."""
        mood = parsed_output.mood
        npc = parsed_output.npc
        
        # Narrator should never be angry
        if mood == "angry" and npc is None:
            return False
        
        # Check player emotion context
        if context.player_emotion:
            player_angry = context.player_emotion.get("angry", 0)
            
            # If player is frustrated, DM should stay calm
            if player_angry > 0.7 and mood not in ["calm", "encouraging"]:
                return False
        
        return True
    
    def _determine_quality(
        self, reward: float, spoiler: bool
    ) -> ResponseQuality:
        """Determine overall response quality from reward."""
        if spoiler:
            return ResponseQuality.HARMFUL
        elif reward >= 1.0:
            return ResponseQuality.EXCELLENT
        elif reward >= 0.3:
            return ResponseQuality.GOOD
        elif reward >= -0.3:
            return ResponseQuality.MEDIOCRE
        else:
            return ResponseQuality.POOR
    
    def generate_preference_pair(
        self,
        good_response: str,
        bad_response: str,
        good_result: EvaluationResult,
        bad_result: EvaluationResult,
    ) -> Dict[str, Any]:
        """
        Generate a preference pair for DPO training.
        
        Args:
            good_response: Better response
            bad_response: Worse response
            good_result: Evaluation of good response
            bad_result: Evaluation of bad response
            
        Returns:
            Dict with chosen/rejected for DPO
        """
        margin = good_result.reward - bad_result.reward
        
        return {
            "chosen": good_response,
            "rejected": bad_response,
            "margin": margin,
            "chosen_reward": good_result.reward,
            "rejected_reward": bad_result.reward,
            "chosen_quality": good_result.quality.value,
            "rejected_quality": bad_result.quality.value,
        }

