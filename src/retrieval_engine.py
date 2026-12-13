"""
Retrieval Engine Module
Handles embedding generation, FAISS indexing, and retrieval
"""
import numpy as np
import faiss
import logging
from typing import List, Dict, Tuple
from pathlib import Path
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class RetrievalEngine:
    """
    Semantic retrieval engine using sentence embeddings and FAISS
    """
    
    def __init__(self, 
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 normalize_embeddings: bool = True):
        """
        Args:
            model_name: HuggingFace model name for embeddings
            normalize_embeddings: Whether to L2-normalize for cosine similarity
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.normalize = normalize_embeddings
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        self.index = None
        self.corpus = None
        
        logger.info(f"Embedding dimension: {self.embedding_dim}")
    
    def embed_texts(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for list of texts
        
        Args:
            texts: List of text strings
            show_progress: Show progress bar
            
        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        logger.info(f"Generating embeddings for {len(texts)} texts")
        
        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize
        )
        
        logger.info(f"Generated embeddings shape: {embeddings.shape}")
        
        return embeddings
    
    def build_index(self, corpus: List[Dict], save_path: str = None) -> np.ndarray:
        """
        Build FAISS index from corpus
        
        Args:
            corpus: List of corpus documents with 'retrieval_text'
            save_path: Optional path to save embeddings
            
        Returns:
            Document embeddings array
        """
        self.corpus = corpus
        
        # Extract texts
        texts = [doc['retrieval_text'] for doc in corpus]
        
        # Generate embeddings
        embeddings = self.embed_texts(texts)
        
        # Save embeddings if path provided
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(save_path, embeddings)
            logger.info(f"Embeddings saved to {save_path}")
        
        # Build FAISS index
        if self.normalize:
            # Use inner product for normalized vectors (equivalent to cosine similarity)
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        else:
            # Use L2 distance
            self.index = faiss.IndexFlatL2(self.embedding_dim)
        
        self.index.add(embeddings.astype('float32'))
        
        logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
        
        return embeddings
    
    def save_index(self, index_path: str):
        """Save FAISS index to file"""
        if self.index is None:
            raise ValueError("No index to save. Build index first.")
        
        index_path = Path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        
        faiss.write_index(self.index, str(index_path))
        logger.info(f"FAISS index saved to {index_path}")
    
    def load_corpus(self, corpus_path: str):
        """
        Load corpus from JSON file
        
        Args:
            corpus_path: Path to corpus JSON file
        """
        import json
        
        corpus_path = Path(corpus_path)
        if not corpus_path.exists():
            raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
        
        with open(corpus_path, 'r', encoding='utf-8') as f:
            self.corpus = json.load(f)
        
        logger.info(f"Loaded corpus with {len(self.corpus)} documents from {corpus_path}")
    
    def load_index(self, index_path: str, corpus: List[Dict] = None):
        """
        Load FAISS index from file
        
        Args:
            index_path: Path to FAISS index file
            corpus: Optional corpus (if not already loaded)
        """
        self.index = faiss.read_index(str(index_path))
        if corpus is not None:
            self.corpus = corpus
        logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")
    
    def retrieve(self, 
                 query: str, 
                 k: int = 5,
                 return_scores: bool = True) -> List[Dict]:
        """
        Retrieve top-k most similar documents for a query
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            return_scores: Include similarity scores
            
        Returns:
            List of retrieved documents with metadata
        """
        if self.index is None or self.corpus is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Embed query
        query_embedding = self.embed_texts([query], show_progress=False)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        # Prepare results
        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            doc = self.corpus[idx].copy()
            doc['rank'] = rank + 1
            doc['similarity_score'] = float(score)
            # Add 'id' field for compatibility (use doc_id if available)
            if 'id' not in doc and 'doc_id' in doc:
                doc['id'] = doc['doc_id']
            results.append(doc)
        
        return results
    
    def batch_retrieve(self, 
                       queries: List[str], 
                       k: int = 5) -> List[List[Dict]]:
        """
        Retrieve for multiple queries
        
        Args:
            queries: List of query texts
            k: Number of documents to retrieve per query
            
        Returns:
            List of retrieval results, one per query
        """
        logger.info(f"Batch retrieval for {len(queries)} queries (k={k})")
        
        # Embed all queries
        query_embeddings = self.embed_texts(queries, show_progress=True)
        
        # Search
        scores, indices = self.index.search(query_embeddings.astype('float32'), k)
        
        # Prepare results
        all_results = []
        for query_idx in range(len(queries)):
            query_results = []
            for rank, (doc_idx, score) in enumerate(zip(indices[query_idx], scores[query_idx])):
                doc = self.corpus[doc_idx].copy()
                doc['rank'] = rank + 1
                doc['similarity_score'] = float(score)
                # Add 'id' field for compatibility
                if 'id' not in doc and 'doc_id' in doc:
                    doc['id'] = doc['doc_id']
                query_results.append(doc)
            all_results.append(query_results)
        
        return all_results
    
    def get_retrieval_features(self, retrieved_docs: List[Dict]) -> Dict:
        """
        Extract features from retrieved documents for analysis
        
        Args:
            retrieved_docs: List of retrieved documents with scores
            
        Returns:
            Dictionary of retrieval features
        """
        if not retrieved_docs:
            return {
                'top1_score': 0.0,
                'top1_top2_diff': 0.0,
                'mean_score': 0.0,
                'max_score': 0.0,
                'min_score': 0.0,
                'score_std': 0.0,
                'mean_text_length': 0.0
            }
        
        scores = [doc['similarity_score'] for doc in retrieved_docs]
        text_lengths = [doc['text_length'] for doc in retrieved_docs]
        
        features = {
            'top1_score': scores[0],
            'top1_top2_diff': scores[0] - scores[1] if len(scores) > 1 else 0.0,
            'mean_score': np.mean(scores),
            'max_score': np.max(scores),
            'min_score': np.min(scores),
            'score_std': np.std(scores),
            'mean_text_length': np.mean(text_lengths)
        }
        
        return features
