from pathlib import Path
from core import Chunk, chunk_text

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".csv", ".pptx"}

def extract_file(path: str | Path) -> list[tuple[str, str]]:
    """Return (text, locator) pairs. PDF and PPTX preserve page/slide labels."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return [(page.extract_text() or "", f"page {i}") for i, page in enumerate(reader.pages, 1)]
    if suffix == ".docx":
        from docx import Document
        doc = Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return [("\n".join(paragraphs), "document text")]
    if suffix in {".txt", ".md", ".csv"}:
        return [(path.read_text(encoding="utf-8", errors="replace"), "document text")]
    if suffix == ".pptx":
        from pptx import Presentation
        prs = Presentation(str(path))
        output = []
        for i, slide in enumerate(prs.slides, 1):
            lines = [shape.text for shape in slide.shapes if hasattr(shape, "text") and shape.text.strip()]
            output.append(("\n".join(lines), f"slide {i}"))
        return output
    raise ValueError(f"Unsupported file type: {suffix}")

def load_chunks(paths: list[str | Path], chunk_size: int = 180, overlap: int = 35) -> list[Chunk]:
    all_chunks = []
    for file_path in paths:
        path = Path(file_path)
        for text, locator in extract_file(path):
            all_chunks.extend(chunk_text(text, path.name, locator, chunk_size, overlap))
    return all_chunks
