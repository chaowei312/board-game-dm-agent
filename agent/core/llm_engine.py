"""
LLM Engine
==========

Wrapper for Qwen3 + LoRA model for DM text generation.
Handles model loading, inference, and prompt formatting.
"""

from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn


@dataclass
class LLMConfig:
    """Configuration for the LLM engine."""
    base_model: str = "Qwen/Qwen3-4B"
    lora_checkpoint: Optional[str] = None
    device: str = "cuda"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    

class LLMEngine:
    """
    Qwen3 + LoRA wrapper for DM response generation.
    
    Features:
    - Load base Qwen3 model with optional LoRA adapter
    - Generate responses with action tokens
    - Efficient inference with proper stopping criteria
    
    Usage:
        engine = LLMEngine(LLMConfig(
            base_model="Qwen/Qwen3-4B",
            lora_checkpoint="models/checkpoints/trained/dm_lora/best"
        ))
        engine.load()
        
        response = engine.generate(prompt)
    """
    
    # Stop tokens for generation
    STOP_TOKENS = [
        "<CONTINUE>",
        "<END_SECTION>",
        "<COMBAT>",
        "<PASS>",
        "Player:",  # Don't generate player responses
    ]
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.device = torch.device(
            self.config.device if torch.cuda.is_available() else "cpu"
        )
        
        self._model = None
        self._tokenizer = None
        self._loaded = False
    
    def load(self) -> None:
        """Load the model and tokenizer."""
        if self._loaded:
            return
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            # Load tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.base_model,
                trust_remote_code=True,
            )
            
            # Load base model
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config.base_model,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            
            # Load LoRA if specified
            if self.config.lora_checkpoint and Path(self.config.lora_checkpoint).exists():
                self._load_lora(self.config.lora_checkpoint)
            
            self._model.eval()
            self._loaded = True
            
        except ImportError:
            print("Warning: transformers not available, using mock model")
            self._model = MockLLM()
            self._tokenizer = MockTokenizer()
            self._loaded = True
    
    def _load_lora(self, checkpoint_path: str) -> None:
        """Load LoRA adapter weights."""
        try:
            from peft import PeftModel
            
            self._model = PeftModel.from_pretrained(
                self._model,
                checkpoint_path,
            )
            print(f"Loaded LoRA adapter from {checkpoint_path}")
            
        except ImportError:
            print("Warning: peft not available, skipping LoRA")
        except Exception as e:
            print(f"Warning: Could not load LoRA: {e}")
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> str:
        """
        Generate a response for the given prompt.
        
        Args:
            prompt: Full prompt including system, context, and user message
            max_new_tokens: Override max tokens
            temperature: Override temperature
            
        Returns:
            Generated response string
        """
        if not self._loaded:
            self.load()
        
        max_tokens = max_new_tokens or self.config.max_new_tokens
        temp = temperature or self.config.temperature
        
        # Tokenize
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        ).to(self.device)
        
        # Build stopping criteria
        stop_token_ids = self._get_stop_token_ids()
        
        # Generate
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temp,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                repetition_penalty=self.config.repetition_penalty,
                do_sample=self.config.do_sample,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
                eos_token_id=stop_token_ids,
                **kwargs,
            )
        
        # Decode only new tokens
        input_length = inputs["input_ids"].shape[1]
        response = self._tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True,
        )
        
        # Clean up response
        response = self._clean_response(response)
        
        return response
    
    def _get_stop_token_ids(self) -> List[int]:
        """Get token IDs for stopping criteria."""
        stop_ids = []
        
        if self._tokenizer.eos_token_id:
            stop_ids.append(self._tokenizer.eos_token_id)
        
        # Try to get IDs for our stop tokens
        for token in self.STOP_TOKENS:
            try:
                token_ids = self._tokenizer.encode(token, add_special_tokens=False)
                if token_ids:
                    stop_ids.extend(token_ids)
            except Exception:
                pass
        
        return list(set(stop_ids))
    
    def _clean_response(self, response: str) -> str:
        """Clean up generated response."""
        # Remove anything after "Player:" if present
        if "Player:" in response:
            response = response.split("Player:")[0]
        
        # Strip whitespace
        response = response.strip()
        
        return response
    
    def generate_with_thinking(
        self,
        prompt: str,
        enable_thinking: bool = True,
        **kwargs,
    ) -> Dict[str, str]:
        """
        Generate response with optional thinking mode (Qwen3 feature).
        
        Returns dict with 'thinking' and 'response' keys.
        """
        if not self._loaded:
            self.load()
        
        # Add thinking instruction if enabled
        if enable_thinking:
            prompt = prompt + "\n\nThink step by step, then respond:\n"
        
        response = self.generate(prompt, **kwargs)
        
        # Try to separate thinking from response
        thinking = ""
        if "<think>" in response and "</think>" in response:
            import re
            think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
            if think_match:
                thinking = think_match.group(1).strip()
                response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL).strip()
        
        return {
            "thinking": thinking,
            "response": response,
        }
    
    def get_tokenizer(self):
        """Get the tokenizer for external use."""
        if not self._loaded:
            self.load()
        return self._tokenizer
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if not self._loaded:
            self.load()
        return len(self._tokenizer.encode(text))


class MockLLM:
    """Mock LLM for testing without loading actual model."""
    
    def generate(self, **kwargs):
        return torch.tensor([[1, 2, 3, 4, 5]])
    
    def eval(self):
        pass


class MockTokenizer:
    """Mock tokenizer for testing."""
    
    pad_token_id = 0
    eos_token_id = 1
    
    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[1, 2, 3]])}
    
    def encode(self, text, **kwargs):
        return [1, 2, 3]
    
    def decode(self, ids, **kwargs):
        return '<MOOD:calm> "This is a test response." <CONTINUE>'

