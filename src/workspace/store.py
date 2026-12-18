"""Document store for user uploads: streamed to disk, validated server-side, indexed in the background.

Design limits, stated plainly:
  * Files are written to disk in 1 MB pieces and hashed on the way, so the store itself never holds a whole file in memory.
    Streamlit's own uploader does buffer a file in memory before this code sees it; direct-to-object-storage uploads are the
    proper answer for very large files and need an architecture decision (see docs/ui_workspace.md).
  * A file can be stored (up to MAX_UPLOAD_MB) without being searchable: text is parsed whole, so files whose text exceeds
    MAX_INDEX_MB are marked failed with that reason instead of exhausting memory.
  * Size and storage-quota checks happen here, never only in the UI.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import BinaryIO, Callable

from hybrid_rag.corpus import Document, chunk_document
from hybrid_rag.data import DATA_DIR, _FRONT

UPLOAD_DIR = DATA_DIR / "uploads"
SAMPLES_DIR = DATA_DIR / "samples"
ALLOWED_EXT = (".md", ".txt", ".pdf")
STATUSES = ("uploaded", "processing", "indexed", "failed")
_PIECE = 1024 * 1024
_LOCKS: dict[str, threading.RLock] = {}
_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ingest")


class UploadError(ValueError):
    """A refusal with a message that is safe and useful to show the user."""


@dataclass(frozen=True)
class UploadLimits:
    max_file_bytes: int = 1024 * 1024 * 1024        # 1 GB per file
    quota_bytes: int = 10 * 1024 ** 3               # 10 GB of original files in total
    max_index_bytes: int = 50 * 1024 * 1024         # text parsed into memory per file

    @classmethod
    def from_env(cls) -> "UploadLimits":
        def num(name: str, default: float) -> float:
            try:
                v = float(os.getenv(name, default))
                return v if v > 0 else default
            except ValueError:
                return default
        return cls(int(num("MAX_UPLOAD_MB", 1024) * 1024 ** 2), int(num("STORAGE_QUOTA_GB", 10) * 1024 ** 3), int(num("MAX_INDEX_MB", 50) * 1024 ** 2))


@dataclass
class DocRecord:
    id: str
    name: str
    size: int
    sha256: str
    uploaded_at: str
    family: str
    version: str
    ext: str
    access: str = "public"
    status: str = "uploaded"
    error: str = ""
    chunks: int = 0
    quarantined: int = 0
    pages: int = 0
    progress: float = 0.0


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "document"


def safe_name(name: str) -> str:
    return re.sub(r"[^\w.\- ]", "_", Path(name.replace("\\", "/")).name).strip(" .") or "upload"


def _sectionise(text: str) -> str:
    """Plain text with no markdown headers becomes sections of about 900 characters at paragraph boundaries, so retrieval has
    units small enough to cite. Text that already has headers is left alone: its own structure is the better boundary."""
    if re.search(r"^#{1,6}\s", text, re.M):
        return text
    parts, cur, n = [], [], 0
    for para in re.split(r"\n\s*\n", text.strip()):
        if cur and n + len(para) > 900:
            parts.append("\n\n".join(cur))
            cur, n = [], 0
        cur.append(para.strip())
        n += len(para)
    if cur:
        parts.append("\n\n".join(cur))
    return "\n\n".join(f"# Part {i}\n{p}" for i, p in enumerate(parts, start=1))


class DocumentStore:
    def __init__(self, base: Path, session_id: str, limits: UploadLimits | None = None):
        if not re.fullmatch(r"[0-9a-f]{32}", session_id):
            raise ValueError("invalid session id")
        self.base, self.limits = Path(base), limits or UploadLimits.from_env()
        self.root = self.base / session_id
        (self.root / "files").mkdir(parents=True, exist_ok=True)
        self._db = self.root / "records.json"
        self.lock = _LOCKS.setdefault(str(self.root), threading.RLock())

    # ---- persistence ------------------------------------------------------------------------------------------
    def _load(self) -> list[DocRecord]:
        try:
            return [DocRecord(**r) for r in json.loads(self._db.read_text())]
        except (FileNotFoundError, json.JSONDecodeError, TypeError):
            return []

    def _save(self, recs: list[DocRecord]) -> None:
        tmp = self._db.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(r) for r in recs]))
        os.replace(tmp, self._db)

    def _update(self, rid: str, **fields) -> None:
        with self.lock:
            recs = self._load()
            for r in recs:
                if r.id == rid:
                    for k, v in fields.items():
                        setattr(r, k, v)
            self._save(recs)

    def records(self) -> list[DocRecord]:
        with self.lock:
            return self._load()

    def get(self, rid: str) -> DocRecord | None:
        return next((r for r in self.records() if r.id == rid), None)

    def _path(self, r: DocRecord) -> Path:
        return self.root / "files" / f"{r.id}{r.ext}"

    # ---- quota ------------------------------------------------------------------------------------------------
    def storage_used(self, whole_server: bool = True) -> int:
        """Bytes of original files. The quota covers the whole server (all sessions), because the disk is shared."""
        root = self.base if whole_server else self.root
        return sum(f.stat().st_size for f in root.rglob("*") if f.is_file() and f.parent.name == "files")

    # ---- upload -----------------------------------------------------------------------------------------------
    def save_stream(self, filename: str, stream: BinaryIO, declared_size: int | None = None, access: str = "public") -> DocRecord:
        name = safe_name(filename)
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise UploadError(f"'{name}': file type {ext or '(none)'} is not supported. Supported: {', '.join(ALLOWED_EXT)}.")
        lim = self.limits
        if declared_size is not None and declared_size > lim.max_file_bytes:
            raise UploadError(f"'{name}' is {human_size(declared_size)}; the limit is {human_size(lim.max_file_bytes)} per file.")
        used = self.storage_used()
        if declared_size is not None and used + declared_size > lim.quota_bytes:
            raise UploadError(f"Not enough storage: {human_size(used)} of {human_size(lim.quota_bytes)} is used and '{name}' needs {human_size(declared_size)}.")
        rid = uuid.uuid4().hex[:12]
        tmp = self.root / "files" / f"{rid}.part"
        h, size = hashlib.sha256(), 0
        try:
            with open(tmp, "wb") as out:
                while True:
                    piece = stream.read(_PIECE)
                    if not piece:
                        break
                    size += len(piece)
                    if size > lim.max_file_bytes:
                        raise UploadError(f"'{name}' exceeds the {human_size(lim.max_file_bytes)} per-file limit.")
                    if used + size > lim.quota_bytes:
                        raise UploadError(f"Storage quota of {human_size(lim.quota_bytes)} would be exceeded by '{name}'.")
                    h.update(piece)
                    out.write(piece)
            if size == 0:
                raise UploadError(f"'{name}' is empty.")
            digest = h.hexdigest()
            with self.lock:
                recs = self._load()
                dup = next((r for r in recs if r.sha256 == digest), None)
                if dup:
                    raise UploadError(f"'{name}' has the same content as '{dup.name}', which is already in the library.")
                family = _slug(name)
                version = max((int(r.version.split(".")[0]) for r in recs if r.family == family), default=0) + 1
                rec = DocRecord(rid, name, size, digest, time.strftime("%Y-%m-%d %H:%M:%S"), family, f"{version}.0", ext, access=access)
                os.replace(tmp, self._path(rec))
                recs.append(rec)
                self._save(recs)
            return rec
        finally:
            tmp.unlink(missing_ok=True)

    # ---- processing -------------------------------------------------------------------------------------------
    def submit(self, rid: str) -> None:
        """Index in the background so the UI stays responsive. Status is polled from the record."""
        _POOL.submit(self.process, rid)

    def process(self, rid: str) -> DocRecord | None:
        r = self.get(rid)
        if r is None:
            return None
        self._update(rid, status="processing", error="", progress=0.0, chunks=0, quarantined=0)
        try:
            doc = self._parse(self.get(rid))
            chunks = chunk_document(doc)
            self._update(rid, status="indexed", chunks=len(chunks), quarantined=sum(c.quarantined for c in chunks), progress=1.0)
        except UploadError as e:
            self._update(rid, status="failed", error=str(e))
        except Exception as e:                                   # a bad file must never take the app down
            self._update(rid, status="failed", error=f"could not be processed ({type(e).__name__})")
        return self.get(rid)

    def _parse(self, r: DocRecord) -> Document:
        path = self._path(r)
        if r.ext == ".pdf":
            text = self._pdf_text(r, path)
        else:
            if r.size > self.limits.max_index_bytes:
                raise UploadError(f"{human_size(r.size)} of text is too large to index in memory (limit {human_size(self.limits.max_index_bytes)}). The file is stored but not searchable.")
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                raise UploadError("the file is not valid UTF-8 text.")
            m = _FRONT.match(text)
            text = m.group(2) if m else text
        text = text.strip()
        if not text:
            raise UploadError("no extractable text (a scanned PDF needs OCR, which is not part of this pipeline).")
        return Document(doc_id=f"{r.family}@{r.version}", doc_family=r.family, version=r.version, source_type="wiki",
                        text=_sectionise(text), metadata={"product": "all", "filename": r.name, "upload_id": r.id}, access=r.access)

    def _pdf_text(self, r: DocRecord, path: Path) -> str:
        try:
            from pypdf import PdfReader               # optional dependency, imported only when a PDF is uploaded
        except ImportError:
            raise UploadError("PDF support needs the optional 'pypdf' package, which is not installed.")
        reader = PdfReader(str(path))
        total, out, size = len(reader.pages), [], 0
        for n, page in enumerate(reader.pages, start=1):          # one page at a time; page numbers come from the file itself
            t = (page.extract_text() or "").strip()
            size += len(t)
            if size > self.limits.max_index_bytes:
                raise UploadError(f"the extracted text exceeds the {human_size(self.limits.max_index_bytes)} indexing limit.")
            if t:
                out.append(f"# Page {n}\n{t}")
            self._update(r.id, progress=n / total, pages=total)
        return "\n\n".join(out)

    # ---- management -------------------------------------------------------------------------------------------
    def delete(self, rid: str) -> bool:
        with self.lock:
            recs = self._load()
            hit = next((x for x in recs if x.id == rid), None)
            if hit is None:
                return False
            self._path(hit).unlink(missing_ok=True)
            self._save([x for x in recs if x.id != rid])
        return True

    def reprocess(self, rid: str) -> None:
        self._update(rid, status="uploaded", error="", progress=0.0)
        self.submit(rid)

    def add_samples(self, access: str = "public") -> tuple[list[DocRecord], list[str]]:
        added, skipped = [], []
        for p in sorted(SAMPLES_DIR.glob("*.md")):
            if p.name == "README.md":
                continue
            try:
                with open(p, "rb") as f:
                    added.append(self.save_stream(p.name, f, p.stat().st_size, access))
            except UploadError as e:
                skipped.append(str(e))
        return added, skipped

    # ---- for the retrievers -----------------------------------------------------------------------------------
    def documents(self) -> list[Document]:
        out = []
        for r in self.records():
            if r.status == "indexed":
                try:
                    out.append(self._parse(r))
                except Exception:
                    continue
        return out

    def fingerprint(self) -> tuple:
        """Changes whenever the searchable set changes; used as the cache key of the retriever built from these documents."""
        return tuple(sorted((r.id, r.sha256, r.access) for r in self.records() if r.status == "indexed"))

    def busy(self) -> bool:
        return any(r.status in ("uploaded", "processing") for r in self.records())
