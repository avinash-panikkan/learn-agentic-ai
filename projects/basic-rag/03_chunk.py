"""Step 3: split a PDF into overlapping chunks (note 04, section 3).

Usage:
  python 03_chunk.py           counts only (no document text printed)
  python 03_chunk.py --show    also print sample chunks (document text!)
"""
import json
import sys
from pathlib import Path

from pypdf import PdfReader  # basic text extraction; tables and layout may get jumbled

DEFAULT_PDF = Path(__file__).parent / "data" / "Trenser EL Encashment FAQs-2027.pdf" # Employee Handbook V3.4.pdf

# Sizes are in words, a rough stand-in for tokens. Starting values, not "correct" ones.
SIZE = 200
OVERLAP = 30  # words repeated between neighbours; must be smaller than SIZE


def chunk_words(words):
    """Cut a list of words into pieces of SIZE that share OVERLAP words."""
    pieces = []
    for start in range(0, len(words), SIZE - OVERLAP):
        pieces.append(" ".join(words[start:start + SIZE]))
        if start + SIZE >= len(words):  # reached the end; avoid a redundant tail
            break
    return pieces


args = [a for a in sys.argv[1:] if a != "--show"]
pdf_path = Path(args[0]) if args else DEFAULT_PDF

pages = PdfReader(pdf_path).pages
chunks = []
empty_pages = []
for page_no, page in enumerate(pages, 1):
    words = (page.extract_text() or "").split()  # split() also drops line breaks
    if not words:
        empty_pages.append(page_no)  # blank, or a scanned image that needs OCR
    # Chunking page by page keeps the page number exact for citations,
    # but a sentence that runs onto the next page gets cut.
    for text in chunk_words(words):
        chunks.append({"id": len(chunks), "page": page_no, "text": text})

# Saved next to the PDF (inside data/, which git ignores). Step 4 reads this.
out_path = pdf_path.parent / "chunks.json"
out_path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")

sizes = [len(c["text"].split()) for c in chunks]
print("Pages:              ", len(pages))
print("Pages with no text: ", empty_pages or "none")
print("Chunks:             ", len(chunks))
if sizes:
    print("Words per chunk:     min", min(sizes), "/ avg", sum(sizes) // len(sizes), "/ max", max(sizes))
    print("Chunks under 30 words:", sum(s < 30 for s in sizes))  # often headings or footers
print("Saved to:           ", out_path)
if not chunks:
    sys.exit("ERROR: no text extracted, so don't continue. Run check_pdf.py to find out why.")

if "--show" in sys.argv:
    for c in chunks[:3]:
        print(f"\n--- chunk {c['id']} (page {c['page']}) ---\n{c['text']}")
    # Show one overlap: the end of a chunk repeats at the start of the next.
    for a, b in zip(chunks, chunks[1:]):
        if a["page"] == b["page"]:
            print(f"\n=== overlap between chunk {a['id']} and {b['id']} ===")
            print("end of first:   ", " ".join(a["text"].split()[-OVERLAP:]))
            print("start of second:", " ".join(b["text"].split()[:OVERLAP]))
            break
