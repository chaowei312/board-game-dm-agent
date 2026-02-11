"""
Dice Rolling System
===================

Handles all dice mechanics for tabletop games.
"""

import random
import re
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class RollResult:
    """Result of a dice roll."""
    expression: str
    rolls: List[int]
    modifier: int
    total: int
    critical: bool = False
    fumble: bool = False


class DiceRoller:
    """
    Dice rolling engine supporting standard RPG notation.
    
    Supports:
    - Standard notation: 1d20, 2d6+3, 4d6-1
    - Advantage/Disadvantage: 2d20kh1 (keep highest), 2d20kl1 (keep lowest)
    - Exploding dice: 1d6! (reroll and add on max)
    """
    
    DICE_PATTERN = re.compile(
        r'(\d+)d(\d+)'  # NdM
        r'(kh\d+|kl\d+)?'  # keep highest/lowest
        r'(!)?'  # exploding
        r'([+-]\d+)?'  # modifier
    )
    
    def roll(self, expression: str) -> RollResult:
        """
        Roll dice using standard notation.
        
        Args:
            expression: Dice expression (e.g., "2d6+3", "1d20")
            
        Returns:
            RollResult with all roll details
        """
        expression = expression.lower().replace(" ", "")
        match = self.DICE_PATTERN.match(expression)
        
        if not match:
            raise ValueError(f"Invalid dice expression: {expression}")
        
        num_dice = int(match.group(1))
        die_size = int(match.group(2))
        keep = match.group(3)
        exploding = match.group(4) is not None
        modifier_str = match.group(5)
        modifier = int(modifier_str) if modifier_str else 0
        
        # Roll the dice
        rolls = [random.randint(1, die_size) for _ in range(num_dice)]
        
        # Handle exploding dice
        if exploding:
            rolls = self._handle_exploding(rolls, die_size)
        
        # Handle keep highest/lowest
        if keep:
            rolls = self._handle_keep(rolls, keep)
        
        total = sum(rolls) + modifier
        
        # Check for critical/fumble (only on d20)
        critical = die_size == 20 and any(r == 20 for r in rolls)
        fumble = die_size == 20 and any(r == 1 for r in rolls)
        
        return RollResult(
            expression=expression,
            rolls=rolls,
            modifier=modifier,
            total=total,
            critical=critical,
            fumble=fumble
        )
    
    def _handle_exploding(self, rolls: List[int], die_size: int, max_explodes: int = 10) -> List[int]:
        """Handle exploding dice (reroll on max)."""
        result = rolls.copy()
        explode_count = 0
        
        while result[-1] == die_size and explode_count < max_explodes:
            new_roll = random.randint(1, die_size)
            result.append(new_roll)
            explode_count += 1
        
        return result
    
    def _handle_keep(self, rolls: List[int], keep: str) -> List[int]:
        """Handle keep highest/lowest."""
        if keep.startswith("kh"):
            n = int(keep[2:])
            return sorted(rolls, reverse=True)[:n]
        elif keep.startswith("kl"):
            n = int(keep[2:])
            return sorted(rolls)[:n]
        return rolls
    
    def roll_ability_scores(self, method: str = "4d6_drop_lowest") -> List[int]:
        """
        Generate ability scores.
        
        Args:
            method: Generation method
                - "4d6_drop_lowest": Roll 4d6, drop lowest (standard)
                - "3d6": Roll 3d6 straight
                - "point_buy": Return standard array
                
        Returns:
            List of 6 ability scores
        """
        if method == "4d6_drop_lowest":
            scores = []
            for _ in range(6):
                rolls = sorted([random.randint(1, 6) for _ in range(4)])
                scores.append(sum(rolls[1:]))  # Drop lowest
            return scores
        elif method == "3d6":
            return [sum(random.randint(1, 6) for _ in range(3)) for _ in range(6)]
        elif method == "point_buy":
            return [15, 14, 13, 12, 10, 8]
        else:
            raise ValueError(f"Unknown method: {method}")

