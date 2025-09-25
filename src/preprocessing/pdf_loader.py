"""
PDF loading utilities for digital and scanned legal documents.

This module provides functionality to load both digital PDFs using LangChain loaders
and scanned PDFs using OCR with PyTesseract as a fallback.
"""

import os
from typing import List, Optional
from pathlib import Path

try:
    from langchain_community.document_loaders import PyPDFLoader, UnstructuredPDFLoader
    from langchain.schema import Document
except ImportError:
    raise ImportError("LangChain not found. Install with: pip install langchain langchain-community")

try:
    from pdf2image import convert_from_path
    import pytesseract
except ImportError:
    raise ImportError("OCR dependencies not found. Install with: pip install pdf2image pytesseract")


def load_digital_pdf(file_path: str, loader_type: str = "pypdf") -> List[Document]:
    """
    Load a digital PDF file using LangChain document loaders.

    Args:
        file_path (str): Path to the PDF file to load
        loader_type (str): Type of loader to use ("pypdf" or "unstructured")

    Returns:
        List[Document]: List of LangChain Document objects with page content and metadata

    Raises:
        FileNotFoundError: If the PDF file doesn't exist
        ValueError: If loader_type is not supported
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if loader_type == "pypdf":
        loader = PyPDFLoader(file_path)
    elif loader_type == "unstructured":
        loader = UnstructuredPDFLoader(file_path)
    else:
        raise ValueError(f"Unsupported loader type: {loader_type}. Use 'pypdf' or 'unstructured'")

    try:
        documents = loader.load()
        # Add file metadata
        for doc in documents:
            doc.metadata.update({
                "source_file": file_path,
                "file_type": "digital_pdf",
                "loader_type": loader_type
            })
        return documents
    except Exception as e:
        raise RuntimeError(f"Failed to load digital PDF {file_path}: {str(e)}")


def ocr_pdf_to_docs(file_path: str,
                   dpi: int = 300,
                   language: str = "eng",
                   psm_config: str = "--psm 6") -> List[Document]:
    """
    Convert a scanned PDF to Document objects using OCR.

    This function converts PDF pages to images and then extracts text using
    Tesseract OCR. Useful for scanned legal documents that can't be read
    with standard PDF text extraction methods.

    Args:
        file_path (str): Path to the PDF file to OCR
        dpi (int): Resolution for PDF to image conversion (default: 300)
        language (str): Tesseract language code (default: "eng")
        psm_config (str): Tesseract Page Segmentation Mode config (default: "--psm 6")

    Returns:
        List[Document]: List of Document objects, one per PDF page

    Raises:
        FileNotFoundError: If the PDF file doesn't exist
        RuntimeError: If OCR processing fails
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    try:
        # Convert PDF pages to images
        images = convert_from_path(file_path, dpi=dpi)
        documents = []

        for page_num, image in enumerate(images):
            # Extract text using OCR
            text = pytesseract.image_to_string(
                image,
                lang=language,
                config=psm_config
            )

            # Create Document with metadata
            doc = Document(
                page_content=text.strip(),
                metadata={
                    "source_file": file_path,
                    "page": page_num,
                    "file_type": "scanned_pdf",
                    "ocr_language": language,
                    "dpi": dpi
                }
            )
            documents.append(doc)

        return documents

    except Exception as e:
        raise RuntimeError(f"OCR processing failed for {file_path}: {str(e)}")


def load_pdf_with_fallback(file_path: str,
                          digital_loader: str = "pypdf",
                          fallback_to_ocr: bool = True) -> List[Document]:
    """
    Load a PDF with automatic fallback to OCR if digital extraction fails.

    First attempts to load the PDF as a digital document. If that fails or
    returns empty/minimal content, falls back to OCR processing.

    Args:
        file_path (str): Path to the PDF file
        digital_loader (str): Type of digital loader to try first
        fallback_to_ocr (bool): Whether to fallback to OCR if digital loading fails

    Returns:
        List[Document]: Extracted documents from the PDF

    Raises:
        FileNotFoundError: If the PDF file doesn't exist
        RuntimeError: If both digital and OCR methods fail
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    # Try digital extraction first
    try:
        documents = load_digital_pdf(file_path, digital_loader)

        # Check if we got meaningful content
        total_text = "".join(doc.page_content for doc in documents)
        if len(total_text.strip()) > 100:  # Threshold for meaningful content
            return documents
        elif not fallback_to_ocr:
            return documents

    except Exception as e:
        if not fallback_to_ocr:
            raise RuntimeError(f"Digital PDF loading failed and OCR fallback disabled: {str(e)}")

    # Fallback to OCR
    if fallback_to_ocr:
        try:
            return ocr_pdf_to_docs(file_path)
        except Exception as e:
            raise RuntimeError(f"Both digital and OCR methods failed for {file_path}: {str(e)}")

    return documents


def batch_load_pdfs(directory: str,
                   pattern: str = "*.pdf",
                   use_fallback: bool = True) -> List[Document]:
    """
    Load multiple PDF files from a directory.

    Args:
        directory (str): Directory containing PDF files
        pattern (str): File pattern to match (default: "*.pdf")
        use_fallback (bool): Whether to use OCR fallback for each file

    Returns:
        List[Document]: Combined documents from all loaded PDFs

    Raises:
        NotADirectoryError: If directory doesn't exist
    """
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise NotADirectoryError(f"Directory not found: {directory}")

    pdf_files = list(dir_path.glob(pattern))
    all_documents = []

    for pdf_file in pdf_files:
        try:
            if use_fallback:
                docs = load_pdf_with_fallback(str(pdf_file))
            else:
                docs = load_digital_pdf(str(pdf_file))
            all_documents.extend(docs)
        except Exception as e:
            print(f"Warning: Failed to load {pdf_file}: {str(e)}")
            continue

    return all_documents