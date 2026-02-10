"""RAG (Retrieval Augmented Generation) system for the SimpleCoder agent.

This module implements AST-based code chunking for more principled code segmentation,
splitting code into semantic units like functions, classes, and methods.
"""

import ast
import os
import glob
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple
import numpy as np
import litellm


@dataclass
class CodeChunk:
    """Represents a chunk of code with metadata."""
    file_path: str
    start_line: int
    end_line: int
    content: str
    chunk_type: str  # "function", "class", "method", "module", "other"
    name: str  # Name of the function/class/method
    embedding: Optional[np.ndarray] = None

    def __str__(self) -> str:
        return f"{self.chunk_type}:{self.name} ({self.file_path}:{self.start_line}-{self.end_line})"


class Embedder:
    """Generates embeddings using litellm."""

    def __init__(self, model: str = "text-embedding-3-small"):
        self._model = model

    def embed(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        response = litellm.embedding(
            model=self._model,
            input=[text]
        )
        return np.array(response.data[0]["embedding"])

    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings for multiple texts."""
        if not texts:
            return []

        # Process in batches to avoid API limits
        batch_size = 20
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = litellm.embedding(
                model=self._model,
                input=batch
            )
            for item in response.data:
                all_embeddings.append(np.array(item["embedding"]))

        return all_embeddings


class ASTCodeChunker:
    """Chunks code using Abstract Syntax Trees for semantic segmentation.

    This chunker extracts meaningful code units:
    - Functions (standalone functions)
    - Classes (entire class definitions)
    - Methods (individual methods within classes)
    - Module-level code (imports, global variables, etc.)
    """

    def __init__(self, min_chunk_lines: int = 3, max_chunk_lines: int = 100):
        self._min_chunk_lines = min_chunk_lines
        self._max_chunk_lines = max_chunk_lines

    def chunk_file(self, file_path: str) -> List[CodeChunk]:
        """Parse a Python file and extract code chunks using AST."""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                source = f.read()
                lines = source.splitlines(keepends=True)
        except Exception:
            return []

        if not source.strip():
            return []

        chunks = []

        try:
            tree = ast.parse(source)
        except SyntaxError:
            # If AST parsing fails, fall back to line-based chunking
            return self._fallback_chunk(file_path, lines)

        # Extract module-level docstring if present
        module_docstring = ast.get_docstring(tree)

        # Track which lines are covered by AST nodes
        covered_lines = set()

        # Process top-level nodes
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                # Standalone function
                chunk = self._extract_function_chunk(node, file_path, lines)
                if chunk:
                    chunks.append(chunk)
                    covered_lines.update(range(node.lineno, node.end_lineno + 1))

            elif isinstance(node, ast.ClassDef):
                # Class definition - extract class and its methods separately
                class_chunks = self._extract_class_chunks(node, file_path, lines)
                chunks.extend(class_chunks)
                covered_lines.update(range(node.lineno, node.end_lineno + 1))

        # Extract module-level code (imports, global variables, etc.)
        module_chunk = self._extract_module_level_code(tree, file_path, lines, covered_lines)
        if module_chunk:
            chunks.insert(0, module_chunk)  # Put module-level code first

        return chunks

    def _extract_function_chunk(
        self,
        node: ast.FunctionDef,
        file_path: str,
        lines: List[str]
    ) -> Optional[CodeChunk]:
        """Extract a function as a code chunk."""
        start_line = node.lineno
        end_line = node.end_lineno or start_line

        # Include decorators
        if node.decorator_list:
            start_line = min(d.lineno for d in node.decorator_list)

        content = ''.join(lines[start_line - 1:end_line])

        if len(content.strip()) < 10:  # Skip trivially small chunks
            return None

        # Get docstring for better semantic understanding
        docstring = ast.get_docstring(node) or ""

        return CodeChunk(
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            content=content,
            chunk_type="function",
            name=node.name
        )

    def _extract_class_chunks(
        self,
        node: ast.ClassDef,
        file_path: str,
        lines: List[str]
    ) -> List[CodeChunk]:
        """Extract a class and its methods as separate chunks."""
        chunks = []

        class_start = node.lineno
        class_end = node.end_lineno or class_start

        # Include decorators
        if node.decorator_list:
            class_start = min(d.lineno for d in node.decorator_list)

        # Extract the full class (for context)
        class_content = ''.join(lines[class_start - 1:class_end])

        # If class is small enough, keep it as one chunk
        if (class_end - class_start) <= self._max_chunk_lines:
            chunks.append(CodeChunk(
                file_path=file_path,
                start_line=class_start,
                end_line=class_end,
                content=class_content,
                chunk_type="class",
                name=node.name
            ))
        else:
            # For large classes, also extract individual methods
            # First, add a class summary (signature + docstring)
            class_summary = self._get_class_summary(node, lines)
            if class_summary:
                chunks.append(CodeChunk(
                    file_path=file_path,
                    start_line=class_start,
                    end_line=class_start + len(class_summary.splitlines()),
                    content=class_summary,
                    chunk_type="class",
                    name=f"{node.name} (summary)"
                ))

            # Extract each method
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    method_chunk = self._extract_method_chunk(item, node.name, file_path, lines)
                    if method_chunk:
                        chunks.append(method_chunk)

        return chunks

    def _extract_method_chunk(
        self,
        node: ast.FunctionDef,
        class_name: str,
        file_path: str,
        lines: List[str]
    ) -> Optional[CodeChunk]:
        """Extract a method as a code chunk."""
        start_line = node.lineno
        end_line = node.end_lineno or start_line

        # Include decorators
        if node.decorator_list:
            start_line = min(d.lineno for d in node.decorator_list)

        content = ''.join(lines[start_line - 1:end_line])

        if len(content.strip()) < 10:
            return None

        return CodeChunk(
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            content=content,
            chunk_type="method",
            name=f"{class_name}.{node.name}"
        )

    def _get_class_summary(self, node: ast.ClassDef, lines: List[str]) -> str:
        """Get a summary of a class (signature + docstring + method signatures)."""
        parts = []

        # Class definition line
        class_line = lines[node.lineno - 1].rstrip()
        parts.append(class_line)

        # Docstring
        docstring = ast.get_docstring(node)
        if docstring:
            parts.append(f'    """{docstring}"""')

        # Method signatures
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method_line = lines[item.lineno - 1].rstrip()
                parts.append(f"    {method_line.strip()}")
                parts.append("        ...")

        return '\n'.join(parts)

    def _extract_module_level_code(
        self,
        tree: ast.Module,
        file_path: str,
        lines: List[str],
        covered_lines: set
    ) -> Optional[CodeChunk]:
        """Extract module-level code (imports, constants, etc.)."""
        module_lines = []
        current_start = None

        for i, line in enumerate(lines, 1):
            if i not in covered_lines:
                if current_start is None:
                    current_start = i
                module_lines.append(line)
            elif module_lines and current_start is not None:
                # We hit a covered line, but we had accumulated some module lines
                break

        if not module_lines:
            return None

        content = ''.join(module_lines[:50])  # Limit module-level to first 50 lines

        if len(content.strip()) < 10:
            return None

        return CodeChunk(
            file_path=file_path,
            start_line=1,
            end_line=min(len(module_lines), 50),
            content=content,
            chunk_type="module",
            name=os.path.basename(file_path)
        )

    def _fallback_chunk(self, file_path: str, lines: List[str]) -> List[CodeChunk]:
        """Fallback to line-based chunking when AST parsing fails."""
        chunks = []
        chunk_size = 30
        overlap = 5

        for start in range(0, len(lines), chunk_size - overlap):
            end = min(start + chunk_size, len(lines))
            content = ''.join(lines[start:end])

            if content.strip():
                chunks.append(CodeChunk(
                    file_path=file_path,
                    start_line=start + 1,
                    end_line=end,
                    content=content,
                    chunk_type="other",
                    name=f"lines_{start+1}_{end}"
                ))

            if end >= len(lines):
                break

        return chunks


class CodeIndexer:
    """Indexes code files using AST-based chunking."""

    def __init__(
        self,
        embedder: Embedder,
        chunker: Optional[ASTCodeChunker] = None
    ):
        self._embedder = embedder
        self._chunker = chunker or ASTCodeChunker()
        self._chunks: List[CodeChunk] = []

    def index_directory(
        self,
        directory: str,
        pattern: str = "**/*.py"
    ) -> int:
        """Index all files matching pattern in directory."""
        directory = os.path.expanduser(directory)
        files = glob.glob(os.path.join(directory, pattern), recursive=True)

        chunks_created = 0
        for file_path in files:
            try:
                file_chunks = self._chunker.chunk_file(file_path)
                self._chunks.extend(file_chunks)
                chunks_created += len(file_chunks)
            except Exception:
                continue  # Skip files that can't be processed

        return chunks_created

    def build_embeddings(self) -> None:
        """Generate embeddings for all indexed chunks."""
        if not self._chunks:
            return

        # Prepare texts with semantic context
        texts = []
        for chunk in self._chunks:
            # Include metadata for better semantic matching
            text = f"Type: {chunk.chunk_type}\nName: {chunk.name}\nFile: {chunk.file_path}\nLines {chunk.start_line}-{chunk.end_line}:\n{chunk.content}"
            texts.append(text)

        # Generate embeddings
        embeddings = self._embedder.embed_batch(texts)

        # Assign embeddings to chunks
        for chunk, embedding in zip(self._chunks, embeddings):
            chunk.embedding = embedding

    def get_chunks(self) -> List[CodeChunk]:
        """Get all indexed chunks."""
        return self._chunks


class RAGRetriever:
    """Retrieves relevant code chunks based on query similarity."""

    def __init__(self, embedder: Embedder, indexer: CodeIndexer):
        self._embedder = embedder
        self._indexer = indexer
        self._is_indexed = False

    def index(self, directory: str, pattern: str = "**/*.py") -> int:
        """Index a directory for retrieval."""
        count = self._indexer.index_directory(directory, pattern)
        if count > 0:
            self._indexer.build_embeddings()
            self._is_indexed = True
        return count

    def retrieve(self, query: str, top_k: int = 5) -> List[CodeChunk]:
        """Retrieve the most relevant code chunks for a query."""
        if not self._is_indexed:
            return []

        chunks = self._indexer.get_chunks()
        if not chunks:
            return []

        # Generate query embedding
        query_embedding = self._embedder.embed(query)

        # Calculate cosine similarity with all chunks
        similarities = []
        for chunk in chunks:
            if chunk.embedding is not None:
                sim = self._cosine_similarity(query_embedding, chunk.embedding)
                similarities.append((sim, chunk))

        # Sort by similarity (descending) and return top_k
        similarities.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in similarities[:top_k]]

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)

    def format_context(self, chunks: List[CodeChunk]) -> str:
        """Format retrieved chunks as context for the LLM."""
        if not chunks:
            return ""

        parts = ["Relevant code from the codebase:\n"]
        for i, chunk in enumerate(chunks, 1):
            parts.append(f"\n--- {chunk.chunk_type.title()}: {chunk.name} ---")
            parts.append(f"File: {chunk.file_path} (lines {chunk.start_line}-{chunk.end_line})")
            parts.append(chunk.content)

        return "\n".join(parts)
