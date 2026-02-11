"""
Action Parser
=============

Parses special tokens from LLM output for game control and TTS emotion.

Token Types:
- MOOD: DM narrator emotion (<MOOD:calm>, <MOOD:happy>, etc.)
- NPC: Character voice emotion (<NPC:angry name="Villain">)
- ACTION: Game actions (<CONTINUE>, <END_SECTION>, <COMBAT>)
- ROLL: Skill checks (<ROLL:perception>, <ROLL:athletics>)
- HINT: Progressive hints (<HINT:1>, <HINT:2>, <HINT:3>)
- PASS: Solution reveal (<PASS>)
"""

import re
from typing import Optional, Tuple, List
from dataclasses import dataclass
from enum import Enum


class ActionType(Enum):
    """Game action types."""
    CONTINUE = "continue"
    END_SECTION = "end_section"
    COMBAT = "combat"
    ROLL = "roll"
    HINT = "hint"
    PASS = "pass"


@dataclass
class ParsedOutput:
    """Result of parsing LLM output."""
    text: str                           # Clean response text (tokens removed)
    mood: Optional[str] = None          # MOOD token value (calm, happy, etc.)
    npc: Optional[Tuple[str, str]] = None  # (emotion, name) if NPC mode
    action: ActionType = ActionType.CONTINUE  # Game action
    action_param: Optional[str] = None  # Action parameter (skill name, hint level)
    raw_output: str = ""                # Original output with tokens
    
    @property
    def is_narrator_mode(self) -> bool:
        """True if DM is speaking as narrator (not as NPC)."""
        return self.npc is None
    
    @property
    def is_section_end(self) -> bool:
        """True if this response ends the current section."""
        return self.action == ActionType.END_SECTION
    
    @property
    def hint_level(self) -> Optional[int]:
        """Get hint level if action is HINT, else None."""
        if self.action == ActionType.HINT and self.action_param:
            try:
                return int(self.action_param)
            except ValueError:
                pass
        return None
    
    @property
    def roll_skill(self) -> Optional[str]:
        """Get skill name if action is ROLL, else None."""
        if self.action == ActionType.ROLL:
            return self.action_param
        return None


class ActionParser:
    """
    Extracts action tokens from LLM output.
    
    Token Format Examples:
    - <MOOD:happy> "The treasure gleams before you!"
    - <NPC:angry name="Villain"> "You dare defy me!"
    - <END_SECTION>
    - <ROLL:perception>
    - <HINT:2>
    - <COMBAT>
    - <PASS>
    
    Usage:
        parser = ActionParser()
        result = parser.parse("<MOOD:calm> The forest is quiet. <CONTINUE>")
        print(result.text)  # "The forest is quiet."
        print(result.mood)  # "calm"
        print(result.action)  # ActionType.CONTINUE
    """
    
    # Token patterns
    MOOD_PATTERN = re.compile(r'<MOOD:(\w+)>', re.IGNORECASE)
    NPC_PATTERN = re.compile(r'<NPC:(\w+)\s+name="([^"]+)">', re.IGNORECASE)
    ACTION_PATTERN = re.compile(r'<(CONTINUE|END_SECTION|COMBAT|PASS)>', re.IGNORECASE)
    ROLL_PATTERN = re.compile(r'<ROLL:(\w+)>', re.IGNORECASE)
    HINT_PATTERN = re.compile(r'<HINT:([123])>', re.IGNORECASE)
    
    # Valid moods for narrator
    VALID_NARRATOR_MOODS = {"calm", "happy", "sad", "ominous", "surprised"}
    
    # Valid emotions for NPCs (full range)
    VALID_NPC_EMOTIONS = {
        "happy", "angry", "sad", "afraid",
        "disgusted", "melancholic", "surprised", "calm"
    }
    
    def parse(self, output: str) -> ParsedOutput:
        """
        Parse LLM output to extract tokens and clean text.
        
        Args:
            output: Raw LLM output string
            
        Returns:
            ParsedOutput with extracted tokens and clean text
        """
        result = ParsedOutput(
            text="",
            raw_output=output,
        )
        
        working_text = output
        
        # Extract NPC token (takes priority over MOOD)
        npc_match = self.NPC_PATTERN.search(working_text)
        if npc_match:
            emotion = npc_match.group(1).lower()
            name = npc_match.group(2)
            
            if emotion in self.VALID_NPC_EMOTIONS:
                result.npc = (emotion, name)
            else:
                # Default to calm if invalid emotion
                result.npc = ("calm", name)
            
            working_text = self.NPC_PATTERN.sub("", working_text)
        
        # Extract MOOD token (only if not NPC mode)
        if result.npc is None:
            mood_match = self.MOOD_PATTERN.search(working_text)
            if mood_match:
                mood = mood_match.group(1).lower()
                
                if mood in self.VALID_NARRATOR_MOODS:
                    result.mood = mood
                else:
                    # Default to calm if invalid mood
                    result.mood = "calm"
                
                working_text = self.MOOD_PATTERN.sub("", working_text)
            else:
                # Default mood if none specified
                result.mood = "calm"
        
        # Extract action tokens (in priority order)
        
        # Check HINT first (most specific)
        hint_match = self.HINT_PATTERN.search(working_text)
        if hint_match:
            result.action = ActionType.HINT
            result.action_param = hint_match.group(1)
            working_text = self.HINT_PATTERN.sub("", working_text)
        
        # Check ROLL
        elif roll_match := self.ROLL_PATTERN.search(working_text):
            result.action = ActionType.ROLL
            result.action_param = roll_match.group(1).lower()
            working_text = self.ROLL_PATTERN.sub("", working_text)
        
        # Check other actions
        else:
            action_match = self.ACTION_PATTERN.search(working_text)
            if action_match:
                action_str = action_match.group(1).upper()
                action_map = {
                    "CONTINUE": ActionType.CONTINUE,
                    "END_SECTION": ActionType.END_SECTION,
                    "COMBAT": ActionType.COMBAT,
                    "PASS": ActionType.PASS,
                }
                result.action = action_map.get(action_str, ActionType.CONTINUE)
                working_text = self.ACTION_PATTERN.sub("", working_text)
        
        # Clean up text
        result.text = self._clean_text(working_text)
        
        return result
    
    def _clean_text(self, text: str) -> str:
        """Clean up text after token removal."""
        # Remove any remaining angle bracket tokens
        text = re.sub(r'<[^>]+>', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Remove quotes if text is fully quoted
        if text.startswith('"') and text.endswith('"'):
            text = text[1:-1].strip()
        
        return text
    
    def validate_output(self, result: ParsedOutput) -> List[str]:
        """
        Validate parsed output for policy violations.
        
        Returns list of warnings/errors.
        """
        warnings = []
        
        # Check for angry narrator (policy violation)
        if result.mood == "angry" and result.npc is None:
            warnings.append("Narrator used 'angry' mood - this is hostile to players")
        
        # Check for PASS without proper context
        if result.action == ActionType.PASS:
            warnings.append("PASS token used - ensure conditions are met")
        
        # Check for empty text
        if not result.text:
            warnings.append("Response has no text content")
        
        return warnings
    
    def format_output(
        self,
        text: str,
        mood: Optional[str] = None,
        npc: Optional[Tuple[str, str]] = None,
        action: ActionType = ActionType.CONTINUE,
        action_param: Optional[str] = None,
    ) -> str:
        """
        Format response with proper tokens (for training data generation).
        
        Args:
            text: Response text
            mood: Narrator mood (ignored if npc is set)
            npc: (emotion, name) tuple for NPC mode
            action: Game action
            action_param: Action parameter (skill name, hint level)
            
        Returns:
            Formatted output string with tokens
        """
        parts = []
        
        # Add emotion token
        if npc:
            emotion, name = npc
            parts.append(f'<NPC:{emotion} name="{name}">')
        elif mood:
            parts.append(f'<MOOD:{mood}>')
        else:
            parts.append('<MOOD:calm>')
        
        # Add text
        parts.append(f'"{text}"')
        
        # Add action token
        if action == ActionType.HINT and action_param:
            parts.append(f'<HINT:{action_param}>')
        elif action == ActionType.ROLL and action_param:
            parts.append(f'<ROLL:{action_param}>')
        elif action == ActionType.END_SECTION:
            parts.append('<END_SECTION>')
        elif action == ActionType.COMBAT:
            parts.append('<COMBAT>')
        elif action == ActionType.PASS:
            parts.append('<PASS>')
        else:
            parts.append('<CONTINUE>')
        
        return ' '.join(parts)


# Convenience function for single-use parsing
def parse_dm_output(output: str) -> ParsedOutput:
    """Parse DM output string into structured result."""
    parser = ActionParser()
    return parser.parse(output)

