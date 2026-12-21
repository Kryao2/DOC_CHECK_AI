"""Validate uploaded documents and expose image page paths for local OCR."""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Iterator

from PIL import Image


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
SUPPORTED_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | {".pdf"}
DEFAULT_MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 10
DEFAULT_RENDER_DPI = 150
_COPY_CHUNK_SIZE = 1024 * 1024


class DocumentIOError(ValueError):
    """Base error for unsupported or unreadable input documents."""


class UnsupportedFileTypeError(DocumentIOError):
    """Raised when the file extension is not supported."""


class FileSizeLimitError(DocumentIOError):
    """Raised when a source exceeds the configured byte limit."""


class PDFPageLimitError(DocumentIOError):
    """Raised when a PDF exceeds the configured page limit."""


@contextmanager
def prepare_document_pages(
    source: str | os.PathLike[str] | BinaryIO | bytes | bytearray,
    *,
    file_name: str | None = None,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
    render_dpi: int = DEFAULT_RENDER_DPI,
    temp_root: str | os.PathLike[str] | None = None,
) -> Iterator[list[Path]]:
    """Validate a file and yield its ordered OCR-ready image page paths.

    Image paths are yielded directly after validation. PDFs are rendered one
    page at a time into a temporary directory. Binary streams and byte strings
    are first copied into that directory. Any temporary files are removed when
    the context exits, including when validation, rendering, or caller code
    raises an exception.
    """
    _validate_limits(max_file_size_bytes, max_pdf_pages, render_dpi)
    source_path: Path | None = None
    temporary_directory: tempfile.TemporaryDirectory[str] | None = None

    try:
        is_path = isinstance(source, (str, os.PathLike))
        source_name = str(source) if is_path else (file_name or getattr(source, "name", ""))
        suffix = Path(str(source_name)).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(f"Unsupported file extension: {suffix or '(none)'}")

        if is_path:
            source_path = Path(source)
            if not source_path.is_file():
                raise DocumentIOError("Input path does not point to a readable file.")
            _check_file_size(source_path.stat().st_size, max_file_size_bytes)
        else:
            temporary_directory = tempfile.TemporaryDirectory(
                prefix="doccheck-", dir=str(temp_root) if temp_root is not None else None
            )
            source_path = Path(temporary_directory.name) / f"source{suffix}"
            _copy_source(source, source_path, max_file_size_bytes)

        if source_path.stat().st_size == 0:
            raise DocumentIOError("Input file is empty.")

        if suffix in SUPPORTED_IMAGE_EXTENSIONS:
            _validate_image(source_path)
            yield [source_path]
            return

        if temporary_directory is None:
            temporary_directory = tempfile.TemporaryDirectory(
                prefix="doccheck-", dir=str(temp_root) if temp_root is not None else None
            )
        page_paths = _render_pdf_pages(
            source_path,
            Path(temporary_directory.name),
            max_pdf_pages=max_pdf_pages,
            render_dpi=render_dpi,
        )
        yield page_paths
    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()


def _validate_limits(max_file_size_bytes: int, max_pdf_pages: int, render_dpi: int) -> None:
    for name, value in (
        ("max_file_size_bytes", max_file_size_bytes),
        ("max_pdf_pages", max_pdf_pages),
        ("render_dpi", render_dpi),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


def _check_file_size(size: int, limit: int) -> None:
    if size > limit:
        raise FileSizeLimitError(f"File exceeds the {limit}-byte size limit.")


def _copy_source(source: Any, destination: Path, max_file_size_bytes: int) -> None:
    if isinstance(source, (bytes, bytearray)):
        _check_file_size(len(source), max_file_size_bytes)
        destination.write_bytes(source)
        return

    if not hasattr(source, "read"):
        raise DocumentIOError("Source must be a file path, byte string, or binary file object.")

    original_position = None
    try:
        if hasattr(source, "tell"):
            original_position = source.tell()
        if hasattr(source, "seek"):
            source.seek(0)
        total = 0
        with destination.open("wb") as output:
            while True:
                chunk = source.read(_COPY_CHUNK_SIZE)
                if not chunk:
                    break
                if not isinstance(chunk, (bytes, bytearray)):
                    raise DocumentIOError("Input stream must provide bytes.")
                total += len(chunk)
                _check_file_size(total, max_file_size_bytes)
                output.write(chunk)
    except DocumentIOError:
        raise
    except Exception as error:
        raise DocumentIOError("Unable to read the uploaded file stream.") from error
    finally:
        if original_position is not None and hasattr(source, "seek"):
            try:
                source.seek(original_position)
            except Exception:
                pass


def _validate_image(path: Path) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.width <= 0 or image.height <= 0:
                raise DocumentIOError("Image has invalid dimensions.")
            image.load()
    except DocumentIOError:
        raise
    except Exception as error:
        raise DocumentIOError("Image is invalid or corrupted.") from error


def _render_pdf_pages(
    path: Path,
    output_directory: Path,
    *,
    max_pdf_pages: int,
    render_dpi: int,
) -> list[Path]:
    try:
        import fitz

        pdf = fitz.open(str(path))
    except Exception as error:
        raise DocumentIOError("PDF is invalid, corrupted, or unreadable.") from error

    try:
        page_count = len(pdf)
        if page_count == 0:
            raise DocumentIOError("PDF contains no pages.")
        if page_count > max_pdf_pages:
            raise PDFPageLimitError(
                f"PDF has {page_count} pages; the limit is {max_pdf_pages}."
            )

        scale = render_dpi / 72.0
        matrix = fitz.Matrix(scale, scale)
        page_paths = []
        for page_index in range(page_count):
            page = pdf.load_page(page_index)
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            page_path = output_directory / f"page_{page_index + 1:03d}.png"
            pixmap.save(str(page_path))
            page_paths.append(page_path)
        return page_paths
    except (PDFPageLimitError, DocumentIOError):
        raise
    except Exception as error:
        raise DocumentIOError("Unable to render one or more PDF pages.") from error
    finally:
        pdf.close()
