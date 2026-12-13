"""
Corpus Builder Module
Creates retrieval corpus from QA pairs
"""
import json
import logging
from typing import List, Dict
from pathlib import Path

logger = logging.getLogger(__name__)


class CorpusBuilder:
    """
    Builds retrieval corpus from question-answer pairs
    
    Since we don't have supporting passages, we use a hybrid approach:
    Each QA pair becomes a retrieval unit with format:
    "Question: [question] Answer: [answer]"
    
    This allows:
    1. Semantic retrieval based on both Q and A
    2. Future expansion to add real supporting contexts
    3. Controlled retrieval quality manipulation
    """
    
    def __init__(self, corpus_format: str = "qa_hybrid"):
        """
        Args:
            corpus_format: Format for corpus documents
                - "qa_hybrid": "Question: X Answer: Y"
                - "answer_only": Just the answer text
                - "question_only": Just the question text
        """
        self.corpus_format = corpus_format
        logger.info(f"Corpus builder initialized with format: {corpus_format}")
    
    def build_corpus(self, qa_dataset: List[Dict]) -> List[Dict]:
        """
        Build retrieval corpus from QA dataset
        
        Args:
            qa_dataset: List of dicts with 'question' and 'answer' keys
            
        Returns:
            List of corpus documents with:
                - doc_id: unique identifier
                - question_id: link to original question
                - retrieval_text: text to be embedded
                - question: original question
                - answer: original answer
        """
        corpus = []
        
        for idx, qa_pair in enumerate(qa_dataset):
            # Get question and answer
            question = qa_pair.get('question', '')
            answer = qa_pair.get('answer', qa_pair.get('gold_answer', ''))
            question_id = qa_pair.get('question_id', f'Q{idx:04d}')
            source_sheet = qa_pair.get('source_sheet', 'unknown')
            
            # Create retrieval text based on format
            if self.corpus_format == "qa_hybrid":
                retrieval_text = f"Question: {question} Answer: {answer}"
            elif self.corpus_format == "answer_only":
                retrieval_text = answer
            elif self.corpus_format == "question_only":
                retrieval_text = question
            else:
                raise ValueError(f"Unknown corpus format: {self.corpus_format}")
            
            doc = {
                'doc_id': question_id,
                'question_id': question_id,
                'retrieval_text': retrieval_text,
                'question': question,
                'answer': answer,
                'source_sheet': source_sheet,
                'text_length': len(retrieval_text)
            }
            
            corpus.append(doc)
        
        logger.info(f"Built corpus with {len(corpus)} documents")
        logger.info(f"Average text length: {sum(d['text_length'] for d in corpus) / len(corpus):.1f} chars")
        
        return corpus
    
    def save_corpus(self, corpus: List[Dict], output_path: str):
        """Save corpus to JSON file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(corpus, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Corpus saved to {output_path}")
    
    @staticmethod
    def load_corpus(corpus_path: str) -> List[Dict]:
        """Load corpus from JSON file"""
        with open(corpus_path, 'r', encoding='utf-8') as f:
            corpus = json.load(f)
        
        logger.info(f"Loaded corpus with {len(corpus)} documents from {corpus_path}")
        
        return corpus
