"""
Data Processing Module
Handles loading and preprocessing of question-answer data
"""
import pandas as pd
import logging
from typing import List, Dict, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class DataLoader:
    """Loads and processes raw QA data from Excel"""
    
    def __init__(self, excel_path: str):
        self.excel_path = excel_path
        
    def load_data(self) -> pd.DataFrame:
        """
        Load data from Excel file
        
        Returns:
            DataFrame with question and answer columns
        """
        logger.info(f"Loading data from {self.excel_path}")
        
        # Load Excel (basit format, tek sheet)
        df = pd.read_excel(self.excel_path)
        
        logger.info(f"Loaded {df.shape[0]} rows with columns: {df.columns.tolist()}")
        
        return df
    
    def standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize column names to lowercase
        
        Args:
            df: DataFrame with question/answer columns
            
        Returns:
            DataFrame with standardized columns
        """
        # Rename columns to lowercase
        df.columns = df.columns.str.lower()
        
        # Ensure we have required columns
        if 'question' not in df.columns or 'answer' not in df.columns:
            raise ValueError(f"DataFrame must have 'question' and 'answer' columns. Found: {df.columns.tolist()}")
        
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess QA data
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        # Make a copy
        df = df.copy()
        
        # Remove rows with missing values
        before_count = len(df)
        df = df.dropna(subset=['question', 'answer'])
        after_count = len(df)
        
        if before_count > after_count:
            logger.info(f"Removed {before_count - after_count} rows with missing values")
        
        # Strip whitespace
        df['question'] = df['question'].str.strip()
        df['answer'] = df['answer'].str.strip()
        
        # Remove empty strings
        df = df[(df['question'] != '') & (df['answer'] != '')]
        
        # Remove duplicates
        before_count = len(df)
        df = df.drop_duplicates(subset=['question', 'answer'])
        after_count = len(df)
        
        if before_count > after_count:
            logger.info(f"Removed {before_count - after_count} duplicate QA pairs")
        
        return df
    
    def load_and_process(self) -> pd.DataFrame:
        """
        Full pipeline: load, standardize, and clean
        
        Returns:
            Processed DataFrame
        """
        # Load data
        df = self.load_data()
        
        # Standardize columns
        df = self.standardize_columns(df)
        
        # Clean data
        df = self.clean_data(df)
        
        # Add source identifier
        df['source_sheet'] = 'main'
        
        logger.info(f"Processed dataset: {len(df)} QA pairs")
        
        return df


def create_qa_dataset(df: pd.DataFrame) -> List[Dict]:
    """
    Convert DataFrame to structured QA dataset
    
    Args:
        df: Processed DataFrame with question, answer columns
        
    Returns:
        List of dictionaries with question_id, question, answer
    """
    dataset = []
    
    for idx, row in df.iterrows():
        qa_pair = {
            'question_id': f"Q{idx:04d}",
            'question': row['question'],
            'answer': row['answer'],
            'source_sheet': row.get('source_sheet', 'main')
        }
        dataset.append(qa_pair)
    
    logger.info(f"Created dataset with {len(dataset)} QA pairs")
    
    return dataset
