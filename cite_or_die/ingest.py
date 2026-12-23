from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import zlib
from pathlib import Path

from .models import Document, PageChunk

SUPPORTED_TEXT_EXTS = {".txt", ".md", ".markdown", ".csv", ".log", ".tsv"}
SUPPORTED_EXTS = SUPPORTED_TEXT_EXTS | {".pdf"}

_PAGE_MARKER_RE = re.compile(r"^\s*(?:---+\s*PAGE\s+\d+\s*---+|\f)\s*$", re.IGNORECASE | re.MULTILINE)


def _clean_text(text: str) -> str:
    text = text.replace("\ufffc", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).rstrip() for line in text.split("\n")]
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _text_readability_score(pages: list[str]) -> float:
    """Score extracted PDF pages to pick the cleanest engine (penalizes CID-shifted gibberish)."""
    joined = " ".join(pages).strip()
    if not joined:
        return 0.0
    words = re.findall(r"[A-Za-z]{2,}", joined)
    single_chars = re.findall(r"(?<!\S)[A-Za-z0-9](?!\S)", joined)
    if not words:
        return 0.01 * len(joined)
    # Multi-letter words reward; isolated single-letter runs ("4 X H V W") heavily penalized
    ratio = len(words) / max(1, len(words) + len(single_chars))
    common_hits = sum(
        1
        for w in words
        if w.lower() in {"the", "and", "of", "to", "in", "is", "for", "that", "with", "on", "as", "are", "was", "be"}
    )
    common_bonus = 1.0 + min(2.0, 20.0 * (common_hits / max(1, len(words))))
    return len(words) * (ratio ** 2) * common_bonus


def _split_text_into_pages(raw: str, max_chars_per_page: int = 3000) -> list[str]:
    if "\f" in raw:
        parts = [_clean_text(p) for p in raw.split("\f")]
        return [p for p in parts if p]
    if _PAGE_MARKER_RE.search(raw):
        parts = [_clean_text(p) for p in _PAGE_MARKER_RE.split(raw)]
        return [p for p in parts if p]
    cleaned = _clean_text(raw)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars_per_page:
        return [cleaned]
    pages: list[str] = []
    paragraphs = cleaned.split("\n\n")
    buf: list[str] = []
    size = 0
    for para in paragraphs:
        if buf and size + len(para) + 2 > max_chars_per_page:
            pages.append("\n\n".join(buf))
            buf = [para]
            size = len(para)
        else:
            buf.append(para)
            size += len(para) + 2
    if buf:
        pages.append("\n\n".join(buf))
    return pages


def _unescape_pdf_literal_bytes(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        ch = data[i]
        if ch == 92 and i + 1 < n:
            nxt = data[i + 1]
            if nxt == ord("n"):
                out.append(10)
                i += 2
            elif nxt == ord("r"):
                out.append(13)
                i += 2
            elif nxt == ord("t"):
                out.append(9)
                i += 2
            elif nxt == ord("b"):
                out.append(8)
                i += 2
            elif nxt == ord("f"):
                out.append(12)
                i += 2
            elif nxt in (ord("("), ord(")"), ord("\\")):
                out.append(nxt)
                i += 2
            elif nxt in (10, 13):
                i += 2
                if nxt == 13 and i < n and data[i] == 10:
                    i += 1
            elif 48 <= nxt <= 55:
                oct_digits = [nxt]
                j = i + 2
                while j < n and len(oct_digits) < 3 and 48 <= data[j] <= 55:
                    oct_digits.append(data[j])
                    j += 1
                out.append(int(bytes(oct_digits).decode("ascii"), 8) & 0xFF)
                i = j
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1
    return bytes(out)


def _hex_to_bytes(hex_bytes: bytes) -> bytes:
    cleaned = re.sub(rb"\s+", b"", hex_bytes)
    if len(cleaned) % 2 == 1:
        cleaned += b"0"
    try:
        return bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return b""


def _decode_utf16_hex(hex_str: str) -> str:
    cleaned = re.sub(r"\s+", "", hex_str)
    if len(cleaned) % 2 == 1:
        cleaned += "0"
    try:
        raw = bytes.fromhex(cleaned)
    except ValueError:
        return ""
    if len(raw) >= 2 and len(raw) % 2 == 0:
        return raw.decode("utf-16-be", errors="replace")
    return raw.decode("latin-1", errors="replace")


def _parse_tounicode_cmap(cmap_bytes: bytes) -> tuple[int, dict[bytes, str]]:
    """Parse PDF /ToUnicode CMap (beginbfchar & beginbfrange) into (code_len, mapping)."""
    text = cmap_bytes.decode("latin-1", errors="replace")
    code_len = 1
    cs_m = re.search(r"begincodespacerange\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", text)
    if cs_m:
        code_len = max(1, len(cs_m.group(1)) // 2)

    mapping: dict[bytes, str] = {}
    for block in re.findall(r"beginbfchar(.*?)endbfchar", text, flags=re.DOTALL):
        for src_h, dst_h in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            src_b = bytes.fromhex(src_h) if len(src_h) % 2 == 0 else bytes.fromhex("0" + src_h)
            mapping[src_b] = _decode_utf16_hex(dst_h)
            code_len = max(code_len, len(src_b))

    for block in re.findall(r"beginbfrange(.*?)endbfrange", text, flags=re.DOTALL):
        # Array form: <start> <end> [<u1> <u2> ...]
        for start_h, end_h, arr_body in re.findall(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*?)\]", block, flags=re.DOTALL
        ):
            start_i = int(start_h, 16)
            end_i = int(end_h, 16)
            b_len = max(1, (len(start_h) + 1) // 2)
            dsts = re.findall(r"<([0-9A-Fa-f]+)>", arr_body)
            for offset, dst_h in enumerate(dsts):
                code_i = start_i + offset
                if code_i > end_i:
                    break
                mapping[code_i.to_bytes(b_len, "big")] = _decode_utf16_hex(dst_h)
            code_len = max(code_len, b_len)

        # Sequential form: <start> <end> <dstStart>
        for start_h, end_h, dst_h in re.findall(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block
        ):
            start_i = int(start_h, 16)
            end_i = int(end_h, 16)
            b_len = max(1, (len(start_h) + 1) // 2)
            dst_i = int(dst_h, 16)
            dst_len = max(2, (len(dst_h) + 1) // 2)
            if end_i - start_i <= 2048:
                for offset in range(end_i - start_i + 1):
                    code_b = (start_i + offset).to_bytes(b_len, "big")
                    u_bytes = (dst_i + offset).to_bytes(dst_len, "big")
                    mapping[code_b] = u_bytes.decode("utf-16-be", errors="replace")
            code_len = max(code_len, b_len)

    return code_len, mapping


def _decode_raw_bytes(raw: bytes, cmap: tuple[int, dict[bytes, str]] | None) -> str:
    if cmap is not None and cmap[1]:
        code_len, table = cmap
        out: list[str] = []
        i = 0
        n = len(raw)
        while i < n:
            matched = False
            for step in (code_len, 2, 1):
                if step <= n - i:
                    key = raw[i : i + step]
                    if key in table:
                        out.append(table[key])
                        i += step
                        matched = True
                        break
            if not matched:
                if code_len == 2 and i + 2 <= n:
                    val = int.from_bytes(raw[i : i + 2], "big")
                    if 32 <= val <= 126:
                        out.append(chr(val))
                    i += 2
                else:
                    b = raw[i]
                    if 32 <= b <= 126:
                        out.append(chr(b))
                    i += 1
        return "".join(out)

    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    if raw.startswith(b"\xff\xfe"):
        return raw[2:].decode("utf-16-le", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _extract_text_from_pdf_stream(
    stream_bytes: bytes,
    font_cmaps: dict[bytes, tuple[int, dict[bytes, str]]] | None = None,
) -> str:
    """Extract text operators (Tj, TJ, ', \") inside BT...ET blocks with optional ToUnicode CMap decoding."""
    cmaps = font_cmaps or {}
    chunks: list[str] = []
    for bt_match in re.finditer(rb"\bBT\b(.*?)\bET\b", stream_bytes, flags=re.DOTALL):
        block = bt_match.group(1)
        lines: list[str] = []
        current: list[str] = []
        active_cmap: tuple[int, dict[bytes, str]] | None = None
        last_tm_y: float | None = None
        i = 0
        n = len(block)
        while i < n:
            b = block[i]
            if b == ord("/"):
                tf_m = re.match(rb"(/[A-Za-z0-9_.-]+)\s+-?\d+(?:\.\d+)?\s+Tf\b", block[i:])
                if tf_m:
                    fname = tf_m.group(1)
                    active_cmap = cmaps.get(fname)
                    i += len(tf_m.group(0))
                    continue
                i += 1
            elif b in b"-0123456789.":
                # Check 6-number Tm (text matrix) first, then 2-number Td / TD
                tm_m = re.match(
                    rb"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+"
                    rb"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+Tm\b",
                    block[i:],
                )
                if tm_m:
                    new_y = float(tm_m.group(6))
                    if last_tm_y is not None and abs(new_y - last_tm_y) > 2.0 and current:
                        lines.append("".join(current))
                        current = []
                    last_tm_y = new_y
                    i += len(tm_m.group(0))
                    continue
                td_m = re.match(rb"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(Td|TD)\b", block[i:])
                if td_m:
                    dy = float(td_m.group(2))
                    if abs(dy) > 1.0 and current:
                        lines.append("".join(current))
                        current = []
                    i += len(td_m.group(0))
                    continue
                i += 1
            elif b == ord("("):
                depth = 1
                j = i + 1
                while j < n and depth > 0:
                    if block[j] == 92:
                        j += 2
                        continue
                    if block[j] == ord("("):
                        depth += 1
                    elif block[j] == ord(")"):
                        depth -= 1
                    j += 1
                raw_lit = _unescape_pdf_literal_bytes(block[i + 1 : j - 1])
                rest = block[j : j + 16].lstrip()
                if rest.startswith((b"Tj", b"'", b'"')):
                    if rest.startswith((b"'", b'"')) and current:
                        lines.append("".join(current))
                        current = []
                    current.append(_decode_raw_bytes(raw_lit, active_cmap))
                i = j
            elif b == ord("["):
                j = i + 1
                arr_parts: list[str] = []
                while j < n and block[j] != ord("]"):
                    if block[j] == ord("("):
                        depth = 1
                        k = j + 1
                        while k < n and depth > 0:
                            if block[k] == 92:
                                k += 2
                                continue
                            if block[k] == ord("("):
                                depth += 1
                            elif block[k] == ord(")"):
                                depth -= 1
                            k += 1
                        raw_lit = _unescape_pdf_literal_bytes(block[j + 1 : k - 1])
                        arr_parts.append(_decode_raw_bytes(raw_lit, active_cmap))
                        j = k
                    elif block[j] == ord("<") and j + 1 < n and block[j + 1] != ord("<"):
                        k = block.find(b">", j + 1)
                        if k == -1:
                            break
                        arr_parts.append(_decode_raw_bytes(_hex_to_bytes(block[j + 1 : k]), active_cmap))
                        j = k + 1
                    else:
                        num_m = re.match(rb"-?\d+(?:\.\d+)?", block[j:])
                        if num_m:
                            try:
                                kern = float(num_m.group(0))
                                if kern < -180:
                                    arr_parts.append(" ")
                            except ValueError:
                                pass
                            j += len(num_m.group(0))
                        else:
                            j += 1
                j += 1
                rest = block[j : j + 16].lstrip()
                if rest.startswith(b"TJ") and arr_parts:
                    current.append("".join(arr_parts))
                i = j
            elif b == ord("<") and i + 1 < n and block[i + 1] != ord("<"):
                j = block.find(b">", i + 1)
                if j == -1:
                    break
                decoded = _decode_raw_bytes(_hex_to_bytes(block[i + 1 : j]), active_cmap)
                rest = block[j + 1 : j + 16].lstrip()
                if rest.startswith((b"Tj", b"'", b'"')):
                    current.append(decoded)
                i = j + 1
            elif block[i : i + 2] == b"T*" and (i == 0 or block[i - 1] in b" \t\r\n"):
                if current:
                    lines.append("".join(current))
                    current = []
                i += 2
            else:
                i += 1
        if current:
            lines.append("".join(current))
        if lines:
            chunks.append("\n".join(lines))
    return _clean_text("\n".join(chunks))


def _decompress_stream(raw_stream: bytes, header: bytes) -> bytes:
    stripped = raw_stream
    if stripped.startswith(b"\r\n"):
        stripped = stripped[2:]
    elif stripped.startswith((b"\n", b"\r")):
        stripped = stripped[1:]
    if stripped.endswith(b"\r\n"):
        stripped = stripped[:-2]
    elif stripped.endswith((b"\n", b"\r")):
        stripped = stripped[:-1]
    if b"/FlateDecode" in header:
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
            try:
                return zlib.decompress(stripped, wbits)
            except zlib.error:
                continue
    return stripped


def extract_pdf_pages_pure_python(pdf_bytes: bytes) -> list[str]:
    """Pure-Python stdlib PDF page text extractor with FlateDecode & ToUnicode CMap support."""
    objects: dict[int, bytes] = {}
    for m in re.finditer(rb"(\d+)\s+\d+\s+obj\b(.*?)\bendobj\b", pdf_bytes, flags=re.DOTALL):
        objects[int(m.group(1))] = m.group(2)

    # 1. Decompress all streams and parse any ToUnicode CMap objects
    streams: dict[int, bytes] = {}
    cmaps_by_obj: dict[int, tuple[int, dict[bytes, str]]] = {}
    for obj_num, body in objects.items():
        sm = re.search(rb"(<<.*?>>)\s*stream(.*?)endstream", body, flags=re.DOTALL)
        if not sm:
            continue
        decoded = _decompress_stream(sm.group(2), sm.group(1))
        streams[obj_num] = decoded
        if b"begincmap" in decoded or b"beginbfchar" in decoded or b"beginbfrange" in decoded:
            cmaps_by_obj[obj_num] = _parse_tounicode_cmap(decoded)

    # 2. Map Font object IDs -> ToUnicode CMap, and Font resource names (/F1 -> CMap)
    font_obj_to_cmap: dict[int, tuple[int, dict[bytes, str]]] = {}
    for obj_num, body in objects.items():
        tu_m = re.search(rb"/ToUnicode\s+(\d+)\s+\d+\s+R", body)
        if tu_m:
            tu_id = int(tu_m.group(1))
            if tu_id in cmaps_by_obj:
                font_obj_to_cmap[obj_num] = cmaps_by_obj[tu_id]

    global_font_cmaps: dict[bytes, tuple[int, dict[bytes, str]]] = {}
    for body in objects.values():
        for fdict_m in re.finditer(rb"/Font\s*<<(.*?)>>", body, flags=re.DOTALL):
            for fname, ref in re.findall(rb"(/[A-Za-z0-9_.-]+)\s+(\d+)\s+\d+\s+R", fdict_m.group(1)):
                fid = int(ref)
                if fid in font_obj_to_cmap:
                    global_font_cmaps[fname] = font_obj_to_cmap[fid]

    # 3. Resolve page-specific font maps + extract page streams
    page_objs: list[tuple[int, bytes]] = [
        (oid, objects[oid]) for oid in sorted(objects) if re.search(rb"/Type\s*/Page\b(?!s)", objects[oid])
    ]
    kids_order: list[int] = []
    for body in objects.values():
        if re.search(rb"/Type\s*/Pages\b", body):
            km = re.search(rb"/Kids\s*\[(.*?)\]", body, flags=re.DOTALL)
            if km:
                for ref in re.findall(rb"(\d+)\s+\d+\s+R", km.group(1)):
                    ref_id = int(ref)
                    if ref_id in objects and re.search(rb"/Type\s*/Page\b(?!s)", objects[ref_id]):
                        kids_order.append(ref_id)

    ordered_page_ids = kids_order if kids_order else [oid for oid, _ in page_objs]
    pages: list[str] = []
    for pid in ordered_page_ids:
        body = objects.get(pid, b"")
        page_fonts = dict(global_font_cmaps)
        res_ref = re.search(rb"/Resources\s+(\d+)\s+\d+\s+R", body)
        res_body = objects.get(int(res_ref.group(1)), b"") if res_ref else body
        for fdict_m in re.finditer(rb"/Font\s*<<(.*?)>>", res_body, flags=re.DOTALL):
            for fname, ref in re.findall(rb"(/[A-Za-z0-9_.-]+)\s+(\d+)\s+\d+\s+R", fdict_m.group(1)):
                fid = int(ref)
                if fid in font_obj_to_cmap:
                    page_fonts[fname] = font_obj_to_cmap[fid]
        # Also handle indirect /Font N 0 R inside /Resources
        fref_m = re.search(rb"/Font\s+(\d+)\s+\d+\s+R", res_body)
        if fref_m:
            fbody = objects.get(int(fref_m.group(1)), b"")
            for fname, ref in re.findall(rb"(/[A-Za-z0-9_.-]+)\s+(\d+)\s+\d+\s+R", fbody):
                fid = int(ref)
                if fid in font_obj_to_cmap:
                    page_fonts[fname] = font_obj_to_cmap[fid]

        cm_arr = re.search(rb"/Contents\s*\[(.*?)\]", body, flags=re.DOTALL)
        cm_single = re.search(rb"/Contents\s+(\d+)\s+\d+\s+R", body)
        content_ids: list[int] = []
        if cm_arr:
            content_ids = [int(r) for r in re.findall(rb"(\d+)\s+\d+\s+R", cm_arr.group(1))]
        elif cm_single:
            content_ids = [int(cm_single.group(1))]
        parts: list[str] = []
        for cid in content_ids:
            if cid in streams:
                txt = _extract_text_from_pdf_stream(streams[cid], page_fonts)
                if txt:
                    parts.append(txt)
        text = _clean_text("\n".join(parts))
        if text:
            pages.append(text)

    if not pages and streams:
        for cid in sorted(streams):
            if cid in cmaps_by_obj:
                continue
            txt = _extract_text_from_pdf_stream(streams[cid], global_font_cmaps)
            if txt:
                pages.append(txt)
    return pages


_MACOS_PDFKIT_JXA = r"""
ObjC.import("PDFKit");
ObjC.import("Foundation");
function run(argv) {
  var path = argv[0];
  var doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(path));
  if (!doc || doc.isNil()) { return JSON.stringify({pages: []}); }
  var n = doc.pageCount;
  var pages = [];
  for (var p = 0; p < n; p++) {
    var pg = doc.pageAtIndex(p);
    var s = pg ? ObjC.unwrap(pg.string) : "";
    pages.push(s || "");
  }
  return JSON.stringify({pages: pages});
}
"""


def _extract_pdf_via_macos_pdfkit(path: Path) -> list[str]:
    """Zero-dependency native macOS PDFKit extractor via built-in osascript (JXA)."""
    if platform.system() != "Darwin":
        return []
    exe = shutil.which("osascript")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "-l", "JavaScript", "-e", _MACOS_PDFKIT_JXA, str(path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    raw_pages = data.get("pages")
    if not isinstance(raw_pages, list):
        return []
    cleaned = [_clean_text(str(p)) for p in raw_pages]
    return [p for p in cleaned if p] if any(cleaned) else []


def _extract_pdf_via_pdftotext(path: Path) -> list[str]:
    exe = shutil.which("pdftotext")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "-layout", str(path), "-"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    return _split_text_into_pages(proc.stdout)


def load_document(path: Path, doc_id: str | None = None) -> Document:
    resolved = path.resolve()
    ext = resolved.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file extension {ext!r} for {resolved}")
    assigned_id = doc_id or resolved.stem

    if ext == ".pdf":
        candidates: list[list[str]] = []
        pdfkit_pages = _extract_pdf_via_macos_pdfkit(resolved)
        if pdfkit_pages:
            candidates.append(pdfkit_pages)
        pdftotext_pages = _extract_pdf_via_pdftotext(resolved)
        if pdftotext_pages:
            candidates.append(pdftotext_pages)
        pure_pages = extract_pdf_pages_pure_python(resolved.read_bytes())
        if pure_pages:
            candidates.append(pure_pages)
        if candidates:
            pages_text = max(candidates, key=_text_readability_score)
            # Reject pure CID-gibberish if readability is near zero
            if _text_readability_score(pages_text) < 2.0 and sum(len(p) for p in pages_text) > 100:
                pages_text = []
        else:
            pages_text = []
    else:
        raw_text = resolved.read_text(encoding="utf-8", errors="replace")
        pages_text = _split_text_into_pages(raw_text)

    chunks = tuple(
        PageChunk(
            doc_id=assigned_id,
            source_path=str(resolved),
            page=idx,
            text=text,
            char_count=len(text),
        )
        for idx, text in enumerate(pages_text, start=1)
    )
    return Document(
        doc_id=assigned_id,
        source_path=str(resolved),
        file_type=ext.lstrip("."),
        pages=chunks,
    )


def load_corpus(paths: list[Path]) -> list[Document]:
    files: list[Path] = []
    for p in paths:
        resolved = p.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Document path does not exist: {p}")
        if resolved.is_dir():
            for child in sorted(resolved.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTS and not child.name.startswith("."):
                    files.append(child)
        elif resolved.is_file():
            files.append(resolved)

    used_ids: set[str] = set()
    docs: list[Document] = []
    for f in files:
        base_id = re.sub(r"[^A-Za-z0-9._-]+", "_", f.stem).strip("_") or "doc"
        cand = base_id
        suffix = 2
        while cand in used_ids:
            cand = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(cand)
        docs.append(load_document(f, doc_id=cand))
    return docs


def write_minimal_pdf(path: Path, pages: list[str], compress: bool = True) -> Path:
    """Create a valid multi-page PDF (optional FlateDecode streams) using only Python stdlib."""
    objs: list[bytes] = []
    page_obj_ids: list[int] = []
    content_obj_ids: list[int] = []
    next_id = 4
    for _ in pages:
        page_obj_ids.append(next_id)
        content_obj_ids.append(next_id + 1)
        next_id += 2

    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids).encode("ascii")
    objs.append(b"<< /Type /Pages /Kids [ " + kids + f" ] /Count {len(pages)} >>".encode("ascii"))
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for pid, cid, text in zip(page_obj_ids, content_obj_ids, pages):
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>".encode("ascii")
        )
        lines = text.splitlines() or [""]
        stream_lines = [b"BT", b"/F1 11 Tf", b"72 720 Td", b"14 TL"]
        for i, line in enumerate(lines):
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            encoded = esc.encode("latin-1", errors="replace")
            if i == 0:
                stream_lines.append(b"(" + encoded + b") Tj")
            else:
                stream_lines.append(b"T* (" + encoded + b") Tj")
        stream_lines.append(b"ET")
        stream_body = b"\n".join(stream_lines) + b"\n"
        if compress:
            comp = zlib.compress(stream_body)
            obj = (
                f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
                + comp
                + b"\nendstream"
            )
        else:
            obj = (
                f"<< /Length {len(stream_body)} >>\nstream\n".encode("ascii")
                + stream_body
                + b"\nendstream"
            )
        objs.append(obj)

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objs, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path
