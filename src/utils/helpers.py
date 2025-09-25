"""
Utility helper functions for the legal document processing system.

This module provides common utility functions used across different
components of the legal RAG system.
"""

import os
import json
import pickle
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import hashlib
import logging
from datetime import datetime

from langchain.schema import Document


def setup_logging(log_level: str = "INFO",
                 log_file: Optional[str] = None) -> logging.Logger:
    """
    Set up logging for the application.

    Args:
        log_level (str): Logging level ("DEBUG", "INFO", "WARNING", "ERROR")
        log_file (Optional[str]): Path to log file (if None, logs to console)

    Returns:
        logging.Logger: Configured logger instance
    """
    # Create logger
    logger = logging.getLogger('legal_rag')
    logger.setLevel(getattr(logging, log_level.upper()))

    # Remove existing handlers to avoid duplicates
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler if specified
    if log_file:
        # Create log directory if it doesn't exist
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def ensure_directory_exists(directory_path: str) -> None:
    """
    Ensure that a directory exists, creating it if necessary.

    Args:
        directory_path (str): Path to the directory to create

    Raises:
        OSError: If directory creation fails
    """
    try:
        os.makedirs(directory_path, exist_ok=True)
    except OSError as e:
        raise OSError(f"Failed to create directory {directory_path}: {str(e)}")


def save_documents_to_json(documents: List[Document],
                          file_path: str,
                          indent: int = 2) -> None:
    """
    Save a list of documents to a JSON file.

    Args:
        documents (List[Document]): Documents to save
        file_path (str): Path to save the JSON file
        indent (int): JSON indentation level

    Raises:
        IOError: If file writing fails
    """
    ensure_directory_exists(os.path.dirname(file_path))

    # Convert documents to serializable format
    doc_dicts = []
    for doc in documents:
        doc_dict = {
            'page_content': doc.page_content,
            'metadata': doc.metadata
        }
        doc_dicts.append(doc_dict)

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(doc_dicts, f, indent=indent, ensure_ascii=False)
    except IOError as e:
        raise IOError(f"Failed to save documents to {file_path}: {str(e)}")


def load_documents_from_json(file_path: str) -> List[Document]:
    """
    Load documents from a JSON file.

    Args:
        file_path (str): Path to the JSON file

    Returns:
        List[Document]: Loaded documents

    Raises:
        FileNotFoundError: If file doesn't exist
        IOError: If file reading fails
        ValueError: If JSON parsing fails
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            doc_dicts = json.load(f)

        documents = []
        for doc_dict in doc_dicts:
            doc = Document(
                page_content=doc_dict['page_content'],
                metadata=doc_dict['metadata']
            )
            documents.append(doc)

        return documents

    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {file_path}: {str(e)}")
    except IOError as e:
        raise IOError(f"Failed to read {file_path}: {str(e)}")


def save_documents_to_pickle(documents: List[Document],
                           file_path: str) -> None:
    """
    Save documents to a pickle file for faster loading.

    Args:
        documents (List[Document]): Documents to save
        file_path (str): Path to save the pickle file

    Raises:
        IOError: If file writing fails
    """
    ensure_directory_exists(os.path.dirname(file_path))

    try:
        with open(file_path, 'wb') as f:
            pickle.dump(documents, f)
    except IOError as e:
        raise IOError(f"Failed to save documents to {file_path}: {str(e)}")


def load_documents_from_pickle(file_path: str) -> List[Document]:
    """
    Load documents from a pickle file.

    Args:
        file_path (str): Path to the pickle file

    Returns:
        List[Document]: Loaded documents

    Raises:
        FileNotFoundError: If file doesn't exist
        IOError: If file reading fails
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    except IOError as e:
        raise IOError(f"Failed to load documents from {file_path}: {str(e)}")


def calculate_content_hash(text: str) -> str:
    """
    Calculate SHA-256 hash of text content for caching and deduplication.

    Args:
        text (str): Text content to hash

    Returns:
        str: Hexadecimal hash string
    """
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def deduplicate_documents(documents: List[Document],
                         use_content_hash: bool = True) -> List[Document]:
    """
    Remove duplicate documents from a list.

    Args:
        documents (List[Document]): Documents to deduplicate
        use_content_hash (bool): Whether to use content hash for comparison

    Returns:
        List[Document]: Deduplicated documents

    Example:
        >>> docs = [doc1, doc2, doc1]  # doc1 appears twice
        >>> unique_docs = deduplicate_documents(docs)
        >>> len(unique_docs)  # Will be 2
    """
    seen_hashes = set()
    unique_documents = []

    for doc in documents:
        if use_content_hash:
            content_hash = calculate_content_hash(doc.page_content)
        else:
            # Use simple content comparison
            content_hash = doc.page_content

        if content_hash not in seen_hashes:
            seen_hashes.add(content_hash)

            # Add hash to metadata for future reference
            if use_content_hash:
                doc.metadata['content_hash'] = content_hash

            unique_documents.append(doc)

    return unique_documents


def filter_documents_by_length(documents: List[Document],
                             min_length: int = 50,
                             max_length: Optional[int] = None) -> List[Document]:
    """
    Filter documents by content length.

    Args:
        documents (List[Document]): Documents to filter
        min_length (int): Minimum content length to keep
        max_length (Optional[int]): Maximum content length to keep (None = no limit)

    Returns:
        List[Document]: Filtered documents
    """
    filtered_docs = []

    for doc in documents:
        content_length = len(doc.page_content)

        # Check minimum length
        if content_length < min_length:
            continue

        # Check maximum length if specified
        if max_length is not None and content_length > max_length:
            continue

        filtered_docs.append(doc)

    return filtered_docs


def get_document_statistics(documents: List[Document]) -> Dict[str, Any]:
    """
    Calculate comprehensive statistics for a collection of documents.

    Args:
        documents (List[Document]): Documents to analyze

    Returns:
        Dict[str, Any]: Statistical information about the documents
    """
    if not documents:
        return {
            'total_documents': 0,
            'total_content_length': 0,
            'average_content_length': 0,
            'min_content_length': 0,
            'max_content_length': 0,
            'content_length_std': 0,
            'unique_sources': 0,
            'file_types': {}
        }

    # Calculate content lengths
    content_lengths = [len(doc.page_content) for doc in documents]
    total_length = sum(content_lengths)
    avg_length = total_length / len(documents)

    # Calculate standard deviation
    variance = sum((length - avg_length) ** 2 for length in content_lengths) / len(documents)
    std_dev = variance ** 0.5

    # Analyze sources and file types
    sources = set()
    file_types = {}

    for doc in documents:
        # Track unique sources
        if 'source_file' in doc.metadata:
            sources.add(doc.metadata['source_file'])

        # Track file types
        if 'file_type' in doc.metadata:
            file_type = doc.metadata['file_type']
            file_types[file_type] = file_types.get(file_type, 0) + 1

    return {
        'total_documents': len(documents),
        'total_content_length': total_length,
        'average_content_length': round(avg_length, 2),
        'min_content_length': min(content_lengths),
        'max_content_length': max(content_lengths),
        'content_length_std': round(std_dev, 2),
        'unique_sources': len(sources),
        'file_types': file_types,
        'sources': list(sources)
    }


def create_processing_report(documents: List[Document],
                           processing_stats: Dict[str, Any],
                           output_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Create a comprehensive processing report.

    Args:
        documents (List[Document]): Processed documents
        processing_stats (Dict[str, Any]): Statistics from processing pipeline
        output_path (Optional[str]): Path to save report as JSON

    Returns:
        Dict[str, Any]: Complete processing report
    """
    doc_stats = get_document_statistics(documents)

    report = {
        'processing_timestamp': datetime.now().isoformat(),
        'processing_stats': processing_stats,
        'document_stats': doc_stats,
        'summary': {
            'files_processed': processing_stats.get('files_processed', 0),
            'chunks_created': doc_stats['total_documents'],
            'total_text_length': doc_stats['total_content_length'],
            'success_rate': processing_stats.get('success_rate', 0),
            'ocr_usage': processing_stats.get('ocr_usage_rate', 0)
        }
    }

    if output_path:
        ensure_directory_exists(os.path.dirname(output_path))
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
        except IOError as e:
            print(f"Warning: Failed to save report to {output_path}: {str(e)}")

    return report


def validate_document_structure(document: Document) -> Dict[str, Any]:
    """
    Validate the structure and content of a document.

    Args:
        document (Document): Document to validate

    Returns:
        Dict[str, Any]: Validation results with issues and recommendations
    """
    issues = []
    recommendations = []

    # Check content length
    content_length = len(document.page_content)
    if content_length == 0:
        issues.append("Document has empty content")
    elif content_length < 10:
        issues.append("Document content is very short")
    elif content_length > 10000:
        recommendations.append("Consider splitting large documents")

    # Check metadata presence
    if not document.metadata:
        issues.append("Document has no metadata")
    else:
        required_fields = ['source_file']
        for field in required_fields:
            if field not in document.metadata:
                issues.append(f"Missing required metadata field: {field}")

    # Check for potential OCR issues
    if 'quality_metrics' in document.metadata:
        metrics = document.metadata['quality_metrics']
        if metrics.get('ocr_error_rate', 0) > 10:
            recommendations.append("High OCR error rate detected - consider manual review")

    return {
        'is_valid': len(issues) == 0,
        'issues': issues,
        'recommendations': recommendations,
        'content_length': content_length,
        'metadata_keys': list(document.metadata.keys())
    }