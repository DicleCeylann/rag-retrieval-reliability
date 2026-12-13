#!/usr/bin/env python3
"""
LLM Generator Module
Mistral-7B Instruct for answer generation with confidence extraction
"""
import torch
import logging
from typing import List, Dict, Any, Optional, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM
import re

logger = logging.getLogger(__name__)


class LLMGenerator:
    """
    LLM-based answer generator using Mistral-7B-Instruct.
    
    Features:
    - Question answering with retrieved context
    - Confidence score extraction (via logprobs)
    - Batch inference support
    - Hallucination detection support
    """
    
    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        device: str = "cuda",
        max_length: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ):
        """
        Initialize LLM generator.
        
        Args:
            model_name: HuggingFace model identifier
            device: 'cuda' or 'cpu'
            max_length: Max tokens for generation
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            do_sample: Whether to use sampling
        """
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() else "cpu"
        self.max_length = max_length
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample
        
        logger.info(f"Loading LLM: {model_name}")
        logger.info(f"Device: {self.device}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        
        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True
        )
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        
        self.model.eval()
        
        logger.info("✓ LLM loaded successfully")
    
    def create_prompt(
        self,
        question: str,
        retrieved_contexts: List[Dict[str, Any]],
        system_message: Optional[str] = None
    ) -> str:
        """
        Create prompt for Mistral-7B-Instruct.
        
        Args:
            question: User question
            retrieved_contexts: List of retrieved documents
            system_message: Optional system instruction
            
        Returns:
            Formatted prompt string
        """
        if system_message is None:
            system_message = (
                "You are a helpful assistant. Answer the question based on the provided context. "
                "If the context doesn't contain the answer, say 'I don't know.'"
            )
        
        # Format retrieved contexts
        context_str = ""
        for i, doc in enumerate(retrieved_contexts, 1):
            context_str += f"[{i}] {doc.get('retrieval_text', doc.get('text', ''))}\n\n"
        
        # Mistral-7B-Instruct format
        prompt = f"""<s>[INST] {system_message}

Context:
{context_str.strip()}

Question: {question}

Please provide a concise answer based on the context above. [/INST]"""
        
        return prompt
    
    def generate_answer(
        self,
        question: str,
        retrieved_contexts: List[Dict[str, Any]],
        return_confidence: bool = True,
        system_message: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate answer for a question with retrieved contexts.
        
        Args:
            question: User question
            retrieved_contexts: List of retrieved documents
            return_confidence: Whether to compute confidence score
            system_message: Optional system instruction
            
        Returns:
            Dictionary with:
                - answer: Generated answer text
                - confidence: Confidence score (if requested)
                - prompt_tokens: Number of prompt tokens
                - generation_tokens: Number of generated tokens
        """
        # Create prompt
        prompt = self.create_prompt(question, retrieved_contexts, system_message)
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048  # Longer for prompt
        ).to(self.device)
        
        prompt_length = inputs['input_ids'].shape[1]
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_length,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=self.do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=return_confidence  # Need scores for confidence
            )
        
        # Decode answer
        generated_ids = outputs.sequences[0][prompt_length:]
        answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        
        result = {
            'answer': answer,
            'prompt_tokens': prompt_length,
            'generation_tokens': len(generated_ids)
        }
        
        # Calculate confidence if requested
        if return_confidence and hasattr(outputs, 'scores') and outputs.scores:
            confidence = self._calculate_confidence(outputs.scores)
            result['confidence'] = confidence
        else:
            result['confidence'] = None
        
        return result
    
    def _calculate_confidence(self, scores: Tuple[torch.Tensor]) -> float:
        """
        Calculate confidence score from generation scores (logprobs).
        
        Args:
            scores: Tuple of logit tensors for each generated token
            
        Returns:
            Confidence score (0-1)
        """
        # Convert logits to probabilities
        probs = []
        for score in scores:
            # score shape: (batch_size, vocab_size)
            prob = torch.softmax(score, dim=-1)
            max_prob = prob.max().item()
            probs.append(max_prob)
        
        # Average probability as confidence
        if probs:
            confidence = sum(probs) / len(probs)
        else:
            confidence = 0.0
        
        return confidence
    
    def batch_generate(
        self,
        questions: List[str],
        all_retrieved_contexts: List[List[Dict[str, Any]]],
        batch_size: int = 4,
        return_confidence: bool = True,
        system_message: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate answers for multiple questions in batches.
        
        Args:
            questions: List of questions
            all_retrieved_contexts: List of retrieved contexts for each question
            batch_size: Batch size for inference
            return_confidence: Whether to compute confidence scores
            system_message: Optional system instruction
            
        Returns:
            List of result dictionaries
        """
        results = []
        
        for i in range(0, len(questions), batch_size):
            batch_questions = questions[i:i+batch_size]
            batch_contexts = all_retrieved_contexts[i:i+batch_size]
            
            for question, contexts in zip(batch_questions, batch_contexts):
                result = self.generate_answer(
                    question=question,
                    retrieved_contexts=contexts,
                    return_confidence=return_confidence,
                    system_message=system_message
                )
                results.append(result)
        
        return results
    
    def evaluate_answer(
        self,
        generated_answer: str,
        gold_answer: str,
        method: str = "exact_match"
    ) -> Dict[str, Any]:
        """
        Evaluate generated answer against gold answer.
        
        Args:
            generated_answer: Generated answer text
            gold_answer: Ground truth answer
            method: Evaluation method ('exact_match', 'fuzzy', 'contains')
            
        Returns:
            Evaluation metrics
        """
        # Normalize text
        gen_norm = self._normalize_text(generated_answer)
        gold_norm = self._normalize_text(gold_answer)
        
        # Exact match
        exact_match = gen_norm == gold_norm
        
        # Contains (gold answer in generated)
        contains = gold_norm in gen_norm
        
        # Token overlap (F1)
        gen_tokens = set(gen_norm.split())
        gold_tokens = set(gold_norm.split())
        
        if len(gen_tokens) == 0 or len(gold_tokens) == 0:
            f1 = 0.0
        else:
            overlap = len(gen_tokens & gold_tokens)
            precision = overlap / len(gen_tokens) if len(gen_tokens) > 0 else 0
            recall = overlap / len(gold_tokens) if len(gold_tokens) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'exact_match': exact_match,
            'contains': contains,
            'token_f1': f1,
            'generated_length': len(generated_answer.split()),
            'gold_length': len(gold_answer.split())
        }
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for comparison."""
        # Lowercase
        text = text.lower()
        # Remove punctuation
        text = re.sub(r'[^\w\s]', '', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text


if __name__ == "__main__":
    # Test the LLM generator
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("🧪 Testing LLM Generator\n")
    
    # Initialize
    generator = LLMGenerator(
        model_name="mistralai/Mistral-7B-Instruct-v0.2",
        device="cuda",  # Change to "cpu" if no GPU
        temperature=0.7
    )
    
    # Test question
    question = "Who composed the first concerto for tuba and orchestra?"
    
    # Mock retrieved contexts
    contexts = [
        {
            "retrieval_text": "Question: Who composed the first ever concerto for tuba and orchestra? Answer: Vaughan Williams",
            "score": 0.95
        },
        {
            "retrieval_text": "Question: What is the capital of France? Answer: Paris",
            "score": 0.65
        }
    ]
    
    # Generate answer
    print(f"Question: {question}\n")
    result = generator.generate_answer(
        question=question,
        retrieved_contexts=contexts,
        return_confidence=True
    )
    
    print(f"Generated Answer: {result['answer']}")
    print(f"Confidence: {result['confidence']:.3f}")
    print(f"Tokens (prompt/generated): {result['prompt_tokens']}/{result['generation_tokens']}")
    
    # Evaluate
    gold_answer = "Vaughan Williams"
    eval_result = generator.evaluate_answer(result['answer'], gold_answer)
    
    print(f"\nEvaluation:")
    print(f"  Exact Match: {eval_result['exact_match']}")
    print(f"  Contains: {eval_result['contains']}")
    print(f"  Token F1: {eval_result['token_f1']:.3f}")
    
    print("\n✅ Test completed!")
