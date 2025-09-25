"""
Document chunking and splitting utilities for legal documents.

This module provides sophisticated document splitting capabilities optimized
for legal text, ensuring chunks maintain context and respect legal document
structure while staying within transformer input limits.
"""

from typing import List, Dict, Optional, Any
import re

try:
    from langchain.text_splitter import (
        RecursiveCharacterTextSplitter,
        TextSplitter
    )
    from langchain.schema import Document
except ImportError:
    raise ImportError("LangChain not found. Install with: pip install langchain")


class LegalDocumentSplitter(RecursiveCharacterTextSplitter):
    """
    Custom text splitter optimized for legal documents.

    Extends LangChain's RecursiveCharacterTextSplitter with legal-specific
    separators and logic to preserve legal document structure and context.
    """

    def __init__(self,
                 chunk_size: int = 1200,
                 chunk_overlap: int = 150,
                 length_function: callable = len,
                 keep_separator: bool = True,
                 **kwargs):
        """
        Initialize the legal document splitter.

        Args:
            chunk_size (int): Maximum size of each chunk in characters
            chunk_overlap (int): Number of characters to overlap between chunks
            length_function (callable): Function to measure chunk length
            keep_separator (bool): Whether to keep separators in the output
            **kwargs: Additional arguments passed to parent class
        """
        # Legal document separators in order of preference
        separators = [
            "\n\n\n",           # Section breaks
            "\n\n",             # Paragraph breaks
            "\n",               # Line breaks
            ". ",               # Sentence endings
            ", ",               # Clause separators
            " ",                # Word boundaries
            ""                  # Character level (last resort)
        ]

        super().__init__(
            separators=separators,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=length_function,
            keep_separator=keep_separator,
            **kwargs
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split a list of documents into smaller chunks.

        Preserves metadata from original documents and adds chunking information.

        Args:
            documents (List[Document]): List of documents to split

        Returns:
            List[Document]: List of document chunks with preserved and enhanced metadata
        """
        chunks = []

        for doc_idx, document in enumerate(documents):
            # Apply legal-specific preprocessing before splitting
            preprocessed_text = self._preprocess_legal_text(document.page_content)

            # Split the preprocessed text
            text_chunks = self.split_text(preprocessed_text)

            # Create Document objects for each chunk
            for chunk_idx, chunk_text in enumerate(text_chunks):
                chunk_metadata = document.metadata.copy()
                chunk_metadata.update({
                    'chunk_index': chunk_idx,
                    'total_chunks': len(text_chunks),
                    'document_index': doc_idx,
                    'chunk_size': len(chunk_text),
                    'chunk_method': 'legal_recursive'
                })

                chunk_doc = Document(
                    page_content=chunk_text,
                    metadata=chunk_metadata
                )
                chunks.append(chunk_doc)

        return chunks

    def _preprocess_legal_text(self, text: str) -> str:
        """
        Preprocess legal text before chunking to improve split quality.

        Args:
            text (str): Raw legal document text

        Returns:
            str: Preprocessed text optimized for chunking
        """
        # Add extra line breaks before legal section headers
        text = re.sub(
            r'\n((?:ARTICLE|SECTION|CLAUSE|WHEREAS|NOW THEREFORE)\s+[IVX0-9]+)',
            r'\n\n\n\1',
            text,
            flags=re.IGNORECASE
        )

        # Add breaks before numbered or lettered subsections
        text = re.sub(
            r'\n((?:\([a-z]\)|\([0-9]+\)|[0-9]+\.|[a-z]\.)\s)',
            r'\n\n\1',
            text
        )

        # Ensure signature blocks are separate
        text = re.sub(
            r'\n((?:SIGNATURE|WITNESS|NOTARY).*?)$',
            r'\n\n\n\1',
            text,
            flags=re.MULTILINE | re.IGNORECASE
        )

        return text


class ContextAwareSplitter:
    """
    Advanced splitter that maintains legal context across chunks.

    This splitter analyzes document structure and ensures that chunks
    maintain meaningful context, especially for complex legal documents
    with nested sections and cross-references.
    """

    def __init__(self,
                 chunk_size: int = 1200,
                 chunk_overlap: int = 200,
                 min_chunk_size: int = 100):
        """
        Initialize the context-aware splitter.

        Args:
            chunk_size (int): Target size for chunks
            chunk_overlap (int): Overlap size to maintain context
            min_chunk_size (int): Minimum acceptable chunk size
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents while preserving legal context and structure.

        Args:
            documents (List[Document]): Documents to split

        Returns:
            List[Document]: Context-aware chunks
        """
        all_chunks = []

        for doc_idx, document in enumerate(documents):
            # Analyze document structure
            structure = self._analyze_document_structure(document.page_content)

            # Create context-aware chunks
            chunks = self._create_contextual_chunks(
                document.page_content,
                structure,
                document.metadata,
                doc_idx
            )

            all_chunks.extend(chunks)

        return all_chunks

    def _analyze_document_structure(self, text: str) -> Dict[str, Any]:
        """
        Analyze the structure of a legal document.

        Args:
            text (str): Document text to analyze

        Returns:
            Dict[str, Any]: Structure information including sections, headers, etc.
        """
        structure = {
            'sections': [],
            'headers': [],
            'paragraphs': [],
            'signature_blocks': [],
            'definitions': []
        }

        lines = text.split('\n')

        for i, line in enumerate(lines):
            line_stripped = line.strip()

            # Identify section headers
            if re.match(r'^(ARTICLE|SECTION|CLAUSE)\s+[IVX0-9]+', line_stripped, re.IGNORECASE):
                structure['sections'].append({
                    'line_num': i,
                    'text': line_stripped,
                    'type': 'major_section'
                })

            # Identify subsection headers
            elif re.match(r'^\([a-z0-9]+\)|^[a-z0-9]+\.', line_stripped):
                structure['headers'].append({
                    'line_num': i,
                    'text': line_stripped,
                    'type': 'subsection'
                })

            # Identify definitions
            elif '"' in line_stripped and 'means' in line_stripped.lower():
                structure['definitions'].append({
                    'line_num': i,
                    'text': line_stripped
                })

            # Identify signature blocks
            elif re.search(r'(signature|witness|notary)', line_stripped, re.IGNORECASE):
                structure['signature_blocks'].append({
                    'line_num': i,
                    'text': line_stripped
                })

        return structure

    def _create_contextual_chunks(self,
                                text: str,
                                structure: Dict[str, Any],
                                base_metadata: Dict[str, Any],
                                doc_idx: int) -> List[Document]:
        """
        Create chunks that preserve legal context based on document structure.

        Args:
            text (str): Document text
            structure (Dict[str, Any]): Analyzed document structure
            base_metadata (Dict[str, Any]): Base metadata to preserve
            doc_idx (int): Document index

        Returns:
            List[Document]: Context-aware document chunks
        """
        chunks = []
        lines = text.split('\n')
        current_chunk_lines = []
        current_chunk_size = 0
        chunk_idx = 0

        # Track current context
        current_section = None
        current_subsection = None

        for i, line in enumerate(lines):
            line_size = len(line) + 1  # +1 for newline

            # Check if this line starts a new major section
            new_section = self._find_structure_at_line(structure['sections'], i)
            if new_section:
                current_section = new_section['text']
                current_subsection = None

            # Check for subsections
            new_subsection = self._find_structure_at_line(structure['headers'], i)
            if new_subsection:
                current_subsection = new_subsection['text']

            # Decide whether to start a new chunk
            should_break = False

            # Always break on major sections (unless chunk is too small)
            if new_section and current_chunk_size > self.min_chunk_size:
                should_break = True

            # Break if adding this line would exceed chunk size
            elif current_chunk_size + line_size > self.chunk_size:
                should_break = True

            if should_break and current_chunk_lines:
                # Create chunk from current lines
                chunk_text = '\n'.join(current_chunk_lines)
                chunk_metadata = base_metadata.copy()
                chunk_metadata.update({
                    'chunk_index': chunk_idx,
                    'document_index': doc_idx,
                    'chunk_size': len(chunk_text),
                    'current_section': current_section,
                    'current_subsection': current_subsection,
                    'chunk_method': 'context_aware'
                })

                chunks.append(Document(
                    page_content=chunk_text,
                    metadata=chunk_metadata
                ))

                # Start new chunk with overlap
                overlap_lines = self._get_overlap_lines(
                    current_chunk_lines,
                    self.chunk_overlap
                )
                current_chunk_lines = overlap_lines
                current_chunk_size = sum(len(line) + 1 for line in overlap_lines)
                chunk_idx += 1

            # Add current line to chunk
            current_chunk_lines.append(line)
            current_chunk_size += line_size

        # Don't forget the last chunk
        if current_chunk_lines:
            chunk_text = '\n'.join(current_chunk_lines)
            chunk_metadata = base_metadata.copy()
            chunk_metadata.update({
                'chunk_index': chunk_idx,
                'document_index': doc_idx,
                'chunk_size': len(chunk_text),
                'current_section': current_section,
                'current_subsection': current_subsection,
                'chunk_method': 'context_aware'
            })

            chunks.append(Document(
                page_content=chunk_text,
                metadata=chunk_metadata
            ))

        return chunks

    def _find_structure_at_line(self, structures: List[Dict], line_num: int) -> Optional[Dict]:
        """Find if a structure element exists at a specific line number."""
        for structure in structures:
            if structure['line_num'] == line_num:
                return structure
        return None

    def _get_overlap_lines(self, lines: List[str], target_overlap: int) -> List[str]:
        """Get the last few lines that fit within the target overlap size."""
        overlap_lines = []
        overlap_size = 0

        for line in reversed(lines):
            line_size = len(line) + 1
            if overlap_size + line_size <= target_overlap:
                overlap_lines.insert(0, line)
                overlap_size += line_size
            else:
                break

        return overlap_lines


def create_legal_splitter(splitter_type: str = "legal_recursive",
                         chunk_size: int = 1200,
                         chunk_overlap: int = 150,
                         **kwargs) -> TextSplitter:
    """
    Factory function to create appropriate legal document splitter.

    Args:
        splitter_type (str): Type of splitter to create
            - "legal_recursive": Standard legal document splitter
            - "context_aware": Advanced context-preserving splitter
        chunk_size (int): Target chunk size
        chunk_overlap (int): Overlap between chunks
        **kwargs: Additional arguments for specific splitters

    Returns:
        TextSplitter: Configured text splitter instance

    Raises:
        ValueError: If splitter_type is not recognized
    """
    if splitter_type == "legal_recursive":
        return LegalDocumentSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            **kwargs
        )
    elif splitter_type == "context_aware":
        return ContextAwareSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown splitter type: {splitter_type}")


def split_documents_with_metadata_preservation(documents: List[Document],
                                             splitter_type: str = "legal_recursive",
                                             chunk_size: int = 1200,
                                             chunk_overlap: int = 150) -> List[Document]:
    """
    Split documents while preserving and enhancing metadata.

    Convenience function that creates a splitter and processes documents
    while ensuring all metadata is properly preserved and enhanced.

    Args:
        documents (List[Document]): Documents to split
        splitter_type (str): Type of splitter to use
        chunk_size (int): Target size for each chunk
        chunk_overlap (int): Overlap between consecutive chunks

    Returns:
        List[Document]: Split documents with preserved metadata

    Example:
        >>> docs = [Document(page_content="Legal text...", metadata={"source": "contract.pdf"})]
        >>> chunks = split_documents_with_metadata_preservation(docs)
        >>> print(f"Created {len(chunks)} chunks from {len(docs)} documents")
    """
    splitter = create_legal_splitter(
        splitter_type=splitter_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    return splitter.split_documents(documents)