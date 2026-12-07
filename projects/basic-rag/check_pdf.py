"""Report a PDF's structure to diagnose extraction problems. Prints no document text."""
import logging
import sys
from pathlib import Path

from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.CRITICAL)  # hide the repeated warnings

DEFAULT_PDF = Path(__file__).parent / "data" / "Trenser EL Encashment FAQs-2027.pdf" # Employee Handbook V3.4.pdf
path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF
raw = path.read_bytes()

print("Size in bytes:       ", len(raw))
print("First 8 bytes:       ", raw[:8])  # a normal PDF starts with b'%PDF-'
print("End marker present:  ", b"%%EOF" in raw[-1024:])  # False suggests a cut-off file
print("Mentions /Encrypt:   ", b"/Encrypt" in raw)

try:
    reader = PdfReader(path)
    print("pypdf says encrypted:", reader.is_encrypted)
    print("Pages:               ", len(reader.pages))
except Exception as error:
    print("pypdf could not open it:", type(error).__name__)
