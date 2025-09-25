"""
Complete preprocessing pipeline for legal documents.

This module provides a unified pipeline that combines PDF loading, text cleaning,
and document splitting into a streamlined workflow for processing legal documents.
"""

import os
from typing import List, Dict, Any, Optional, Union
from pathlib import Path

from langchain.schema import Document

from .pdf_loader import load_pdf_with_fallback, batch_load_pdfs
from .text_cleaner import full_text_cleaning_pipeline, analyze_text_quality
from .document_splitter import split_documents_with_metadata_preservation


class LegalDocumentProcessor:
    """
    Complete preprocessing pipeline for legal documents.

    This class orchestrates the entire preprocessing workflow from raw PDFs
    to clean, chunked documents ready for embedding and retrieval.
    """

    def __init__(self,
                 chunk_size: int = 1200,
                 chunk_overlap: int = 150,
                 splitter_type: str = "legal_recursive",
                 enable_ocr_fallback: bool = True,
                 clean_text: bool = True):
        """
        Initialize the legal document processor.

        Args:
            chunk_size (int): Target size for document chunks
            chunk_overlap (int): Overlap between consecutive chunks
            splitter_type (str): Type of document splitter to use
            enable_ocr_fallback (bool): Whether to use OCR for scanned documents
            clean_text (bool): Whether to apply text cleaning pipeline
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter_type = splitter_type
        self.enable_ocr_fallback = enable_ocr_fallback
        self.clean_text = clean_text

        # Processing statistics
        self.stats = {
            'files_processed': 0,
            'files_failed': 0,
            'total_documents': 0,
            'total_chunks': 0,
            'ocr_files': 0,
            'digital_files': 0
        }

    def process_single_file(self, file_path: str) -> List[Document]:
        """
        Process a single PDF file through the complete pipeline.

        Args:
            file_path (str): Path to the PDF file to process

        Returns:
            List[Document]: Processed and chunked documents

        Raises:
            FileNotFoundError: If the file doesn't exist
            RuntimeError: If processing fails
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            # Step 1: Load PDF (with OCR fallback if enabled)
            documents = load_pdf_with_fallback(
                file_path=file_path,
                fallback_to_ocr=self.enable_ocr_fallback
            )

            # Update statistics
            self.stats['files_processed'] += 1
            self.stats['total_documents'] += len(documents)

            # Check if OCR was used
            if any(doc.metadata.get('file_type') == 'scanned_pdf' for doc in documents):
                self.stats['ocr_files'] += 1
            else:
                self.stats['digital_files'] += 1

            # Step 2: Clean text if enabled
            if self.clean_text:
                documents = self._clean_documents(documents)

            # Step 3: Split into chunks
            chunks = split_documents_with_metadata_preservation(
                documents=documents,
                splitter_type=self.splitter_type,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )

            self.stats['total_chunks'] += len(chunks)

            # Add processing metadata
            for chunk in chunks:
                chunk.metadata.update({
                    'processed_by': 'LegalDocumentProcessor',
                    'processing_config': {
                        'chunk_size': self.chunk_size,
                        'chunk_overlap': self.chunk_overlap,
                        'splitter_type': self.splitter_type,
                        'text_cleaned': self.clean_text
                    }
                })

            return chunks

        except Exception as e:
            self.stats['files_failed'] += 1
            raise RuntimeError(f"Failed to process {file_path}: {str(e)}")

    def process_directory(self,
                         directory_path: str,
                         file_pattern: str = "*.pdf",
                         skip_errors: bool = True) -> List[Document]:
        """
        Process all PDF files in a directory.

        Args:
            directory_path (str): Path to directory containing PDF files
            file_pattern (str): Pattern to match files (default: "*.pdf")
            skip_errors (bool): Whether to skip files that fail processing

        Returns:
            List[Document]: All processed chunks from directory

        Raises:
            NotADirectoryError: If directory doesn't exist
        """
        if not os.path.exists(directory_path) or not os.path.isdir(directory_path):
            raise NotADirectoryError(f"Directory not found: {directory_path}")

        all_chunks = []
        pdf_files = list(Path(directory_path).glob(file_pattern))

        if not pdf_files:
            print(f"No files matching '{file_pattern}' found in {directory_path}")
            return all_chunks

        print(f"Processing {len(pdf_files)} files from {directory_path}")

        for pdf_file in pdf_files:
            try:
                chunks = self.process_single_file(str(pdf_file))
                all_chunks.extend(chunks)
                print(f"✓ Processed {pdf_file.name}: {len(chunks)} chunks")

            except Exception as e:
                if skip_errors:
                    print(f"✗ Failed to process {pdf_file.name}: {str(e)}")
                    continue
                else:
                    raise

        return all_chunks

    def process_files(self, file_paths: List[str], skip_errors: bool = True) -> List[Document]:
        """
        Process a list of specific PDF files.

        Args:
            file_paths (List[str]): List of PDF file paths to process
            skip_errors (bool): Whether to skip files that fail processing

        Returns:
            List[Document]: All processed chunks from files
        """
        all_chunks = []

        for file_path in file_paths:
            try:
                chunks = self.process_single_file(file_path)
                all_chunks.extend(chunks)
                print(f"✓ Processed {os.path.basename(file_path)}: {len(chunks)} chunks")

            except Exception as e:
                if skip_errors:
                    print(f"✗ Failed to process {os.path.basename(file_path)}: {str(e)}")
                    continue
                else:
                    raise

        return all_chunks

    def _clean_documents(self, documents: List[Document]) -> List[Document]:
        """
        Apply text cleaning pipeline to documents.

        Args:
            documents (List[Document]): Documents to clean

        Returns:
            List[Document]: Documents with cleaned text
        """
        cleaned_documents = []

        for doc in documents:
            # Clean the text
            cleaned_text = full_text_cleaning_pipeline(
                doc.page_content,
                remove_repeated=True,
                unglue=True,
                clean_artifacts=True
            )

            # Analyze text quality
            quality_metrics = analyze_text_quality(cleaned_text)

            # Create new document with cleaned text
            cleaned_doc = Document(
                page_content=cleaned_text,
                metadata={
                    **doc.metadata,
                    'text_cleaned': True,
                    'original_length': len(doc.page_content),
                    'cleaned_length': len(cleaned_text),
                    'quality_metrics': quality_metrics
                }
            )

            cleaned_documents.append(cleaned_doc)

        return cleaned_documents

    def get_processing_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive processing statistics.

        Returns:
            Dict[str, Any]: Processing statistics and metrics
        """
        stats = self.stats.copy()

        # Calculate derived metrics
        if stats['files_processed'] > 0:
            stats['success_rate'] = (
                (stats['files_processed'] - stats['files_failed']) /
                stats['files_processed'] * 100
            )
            stats['avg_chunks_per_file'] = stats['total_chunks'] / stats['files_processed']
            stats['avg_documents_per_file'] = stats['total_documents'] / stats['files_processed']
        else:
            stats['success_rate'] = 0
            stats['avg_chunks_per_file'] = 0
            stats['avg_documents_per_file'] = 0

        stats['ocr_usage_rate'] = (
            stats['ocr_files'] / max(stats['files_processed'], 1) * 100
        )

        return stats

    def reset_stats(self):
        """Reset processing statistics."""
        self.stats = {
            'files_processed': 0,
            'files_failed': 0,
            'total_documents': 0,
            'total_chunks': 0,
            'ocr_files': 0,
            'digital_files': 0
        }


def create_processing_pipeline(config: Optional[Dict[str, Any]] = None) -> LegalDocumentProcessor:
    """
    Create a legal document processing pipeline with specified configuration.

    Args:
        config (Optional[Dict[str, Any]]): Configuration parameters including:
            - chunk_size: Target chunk size (default: 1200)
            - chunk_overlap: Overlap between chunks (default: 150)
            - splitter_type: Document splitter type (default: "legal_recursive")
            - enable_ocr_fallback: Enable OCR for scanned docs (default: True)
            - clean_text: Enable text cleaning (default: True)

    Returns:
        LegalDocumentProcessor: Configured processor instance

    Example:
        >>> config = {"chunk_size": 1000, "chunk_overlap": 200}
        >>> processor = create_processing_pipeline(config)
        >>> chunks = processor.process_single_file("contract.pdf")
    """
    if config is None:
        config = {}

    return LegalDocumentProcessor(
        chunk_size=config.get('chunk_size', 1200),
        chunk_overlap=config.get('chunk_overlap', 150),
        splitter_type=config.get('splitter_type', 'legal_recursive'),
        enable_ocr_fallback=config.get('enable_ocr_fallback', True),
        clean_text=config.get('clean_text', True)
    )


def quick_process_pdf(file_path: str,
                     chunk_size: int = 1200,
                     clean_text: bool = True) -> List[Document]:
    """
    Quick processing function for single PDF files.

    Convenience function for simple use cases where you just need to
    process a single PDF with default settings.

    Args:
        file_path (str): Path to PDF file
        chunk_size (int): Target chunk size
        clean_text (bool): Whether to clean text

    Returns:
        List[Document]: Processed document chunks

    Example:
        >>> chunks = quick_process_pdf("legal_document.pdf")
        >>> print(f"Created {len(chunks)} chunks")
    """
    processor = LegalDocumentProcessor(
        chunk_size=chunk_size,
        clean_text=clean_text
    )

    return processor.process_single_file(file_path)


def batch_process_pdfs(directory_path: str,
                      output_stats: bool = True,
                      **kwargs) -> List[Document]:
    """
    Batch process all PDFs in a directory with progress reporting.

    Args:
        directory_path (str): Directory containing PDF files
        output_stats (bool): Whether to print processing statistics
        **kwargs: Additional arguments passed to LegalDocumentProcessor

    Returns:
        List[Document]: All processed document chunks

    Example:
        >>> chunks = batch_process_pdfs("./legal_docs/", chunk_size=1000)
        >>> print(f"Processed into {len(chunks)} total chunks")
    """
    processor = LegalDocumentProcessor(**kwargs)
    chunks = processor.process_directory(directory_path)

    if output_stats:
        stats = processor.get_processing_stats()
        print("\n=== Processing Statistics ===")
        print(f"Files processed: {stats['files_processed']}")
        print(f"Files failed: {stats['files_failed']}")
        print(f"Success rate: {stats['success_rate']:.1f}%")
        print(f"Total chunks created: {stats['total_chunks']}")
        print(f"Average chunks per file: {stats['avg_chunks_per_file']:.1f}")
        print(f"OCR usage rate: {stats['ocr_usage_rate']:.1f}%")

    return chunks