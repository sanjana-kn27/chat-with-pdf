import re
from pypdf import PdfReader

def read_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + " "
    return text

def chunk_text(text, size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks

def chunk_by_section(text, max_size=1500):
    parts = re.split(r"(?=[^\x00-\x7F]+ Step \d+)", text)
    chunks = []
    for part in parts:
        part = part.strip()
        if len(part) < 50:
            continue
        if len(part) > max_size:
            chunks.extend(chunk_text(part, size=1000, overlap=200))
        else:
            chunks.append(part)
    return chunks
