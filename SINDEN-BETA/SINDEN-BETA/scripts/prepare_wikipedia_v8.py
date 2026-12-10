import bz2
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import quote

import mwparserfromhell


SOURCE = Path(
    "data/raw/idwiki-20261101-part1.xml-p1p1500000.bz2"
)

OUTPUT = Path("data/processed/idwiki_pilot_v8.jsonl")
TEMP_OUTPUT = OUTPUT.with_suffix(".jsonl.tmp")

MAX_DOCUMENTS = 100_000
MAX_OUTPUT_BYTES = 2 * 1024 * 1024 * 1024
MIN_TEXT_LENGTH = 200
MAX_ARTICLE_CHARS = 500_000

IMAGE_PREFIX = re.compile(
    r"\[\[(?:berkas|file|image|gambar)\s*:",
    re.IGNORECASE,
)


def normalize(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_text(element, name):
    if element is None:
        return ""

    node = element.find(f"{{*}}{name}")

    return (
        node.text.strip()
        if node is not None and node.text
        else ""
    )


def remove_malformed_file_fragments(text):
    """
    Fallback untuk markup gambar yang gagal dikenali parser.

    Batas penghapusan:
    - Jika ada wikilink bersarang, berhenti setelah wikilink
      bersarang pertama ditutup.
    - Jika tidak ada wikilink bersarang, cari penutup gambar.
    - Jika penutup tidak ditemukan, batasi ke baris yang sama.

    Jangan pernah menghapus sampai akhir artikel.
    """
    while True:
        match = IMAGE_PREFIX.search(text)

        if not match:
            break

        start = match.start()
        content_start = match.end()

        nested = text.find("[[", content_start)
        line_end = text.find("\n", content_start)
        closing = text.find("]]", content_start)

        if line_end < 0:
            line_end = len(text)

        if nested >= 0 and nested < line_end:
            nested_close = text.find("]]", nested + 2)

            if nested_close >= 0:
                end = nested_close + 2

                # Tangani satu kurung penutup ekstra dari
                # markup gambar rusak seperti [[[...]]].
                if end < len(text) and text[end] == "]":
                    end += 1
            else:
                end = line_end

        elif closing >= 0 and closing < line_end:
            end = closing + 2

        else:
            # Gambar multiline tanpa wikilink bersarang.
            multiline_close = re.search(
                r"(?m)^\s*\]\]\s*$",
                text[content_start:],
            )

            if multiline_close:
                end = (
                    content_start
                    + multiline_close.end()
                )
            else:
                end = line_end

        text = text[:start] + " " + text[end:]

    return text


def remove_table_syntax(text):
    output = []

    for line in text.splitlines():
        stripped = line.strip()

        if stripped.startswith("{|") or stripped == "|}":
            continue

        if stripped.startswith("|-"):
            continue

        if stripped.startswith("|+"):
            output.append(stripped[2:].strip())
            continue

        if stripped.startswith(("|", "!")):
            line = stripped[1:]
            line = re.sub(r"\s*(\|\||!!)\s*", " ", line)
            output.append(line)
        else:
            output.append(line)

    return "\n".join(output)


MONTHS_ID = [
    "",
    "Januari", "Februari", "Maret", "April",
    "Mei", "Juni", "Juli", "Agustus",
    "September", "Oktober", "November", "Desember",
]


def plain_value(value):
    parsed = mwparserfromhell.parse(str(value))
    return normalize(str(parsed.strip_code(
        normalize=True,
        collapse=True,
    )))


def template_values(node):
    values = []

    for param in node.params:
        value = plain_value(param.value)

        if not value:
            continue

        if param.showkey:
            key = plain_value(param.name)
            values.append(f"{key}: {value}")
        else:
            values.append(value)

    return values


def render_date(year, month, day):
    try:
        year = int(year)
        month = int(month)
        day = int(day)

        if not 1 <= month <= 12 or not 1 <= day <= 31:
            return ""

        return f"{day} {MONTHS_ID[month]} {year}"
    except (ValueError, TypeError):
        return ""


def render_informative_template(node):
    name = " ".join(str(node.name).strip().lower().split())
    values = template_values(node)

    if not values:
        return ""

    positional = [
        plain_value(param.value)
        for param in node.params
        if not param.showkey
    ]

    positional = [value for value in positional if value]

    if name in {"desa", "kecamatan"}:
        return "Data administrasi: " + "; ".join(values)

    if name == "lahirmati":
        raw = [
            plain_value(param.value)
            for param in node.params
            if not param.showkey
        ]

        raw += [""] * (8 - len(raw))

        birth = render_date(raw[3], raw[2], raw[1])
        death = render_date(raw[7], raw[6], raw[5])

        parts = []

        if raw[0]:
            parts.append("Tempat lahir: " + raw[0])
        if birth:
            parts.append("Tanggal lahir: " + birth)
        if raw[4]:
            parts.append("Tempat meninggal: " + raw[4])
        if death:
            parts.append("Tanggal meninggal: " + death)

        return "; ".join(parts) if parts else "; ".join(values)

    if name == "birth date and age":
        if len(positional) >= 3:
            date = render_date(
                positional[0],
                positional[1],
                positional[2],
            )
            if date:
                return "Tanggal lahir: " + date

        return "Tanggal lahir: " + "; ".join(values)

    if name == "coord":
        return "Koordinat geografis: " + " ".join(positional)

    if name == "convert":
        units = {
            "km2": "km²", "km²": "km²",
            "m2": "m²", "m²": "m²",
            "cm2": "cm²", "cm²": "cm²",
            "mm2": "mm²", "mm²": "mm²",
            "m3": "m³", "m³": "m³",
            "sqmi": "sq mi",
        }

        if len(positional) >= 2:
            unit = units.get(
                positional[1].lower(),
                positional[1],
            )
            return f"{positional[0]} {unit}"

        return "; ".join(values)

    if name == "ipa":
        return "Pelafalan IPA: " + "; ".join(values)

    if name == "alkitab":
        return "Referensi Alkitab: " + "; ".join(values)

    if name == "fs player":
        return "Data pemain: " + "; ".join(values)

    if name == "negara":
        return "; ".join(values)

    if name == "refdagri":
        return "Referensi data administrasi: " + "; ".join(values)

    if name == "f1":
        return "Formula 1: " + "; ".join(values)

    return ""

def clean_wikitext(raw):
    # Normalisasi tag referensi rusak: <ref_name= menjadi <ref name=.
    raw = re.sub(
        r"<ref_name(?=\s|=)",
        "<ref name",
        raw,
        flags=re.IGNORECASE,
    )

    # Decode delimiter ref yang di-escape sebagian oleh sumber Wikipedia.
    text = re.sub(
        r"&lt;(/?ref)\b",
        r"<\1",
        raw,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(?i)(</?ref\b[^>]*)&gt;",
        r"\1>",
        text,
    )

    # Hapus markup references nonstandar yang memiliki penutup />.
    text = re.sub(
        r"<references:\s*.*?/>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # Hapus placeholder referensi editorial yang diketahui.
    text = re.sub(
        r"<<referensi\?>>",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # 1. Hapus reference lengkap, termasuk isi template di dalamnya.
    text = re.sub(
        r"<ref\b[^>]*/\s*>",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"<ref\b[^>]*>.*?</ref\s*>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # 2. Hapus tag ref pembuka yang tidak memiliki penutup.
    # Isi teks setelah tag tetap dipertahankan.
    text = re.sub(
        r"<ref\b[^>]*>",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"</ref\s*>",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # Fallback: hapus token pembuka ref yang rusak tanpa membuang kalimat.
    text = re.sub(r"<ref\b", " ", text, flags=re.IGNORECASE)

    # 3. Hapus komentar HTML.
    text = re.sub(
        r"<!--.*?-->",
        " ",
        text,
        flags=re.DOTALL,
    )

    code = mwparserfromhell.parse(text)

    # 4. Hapus kategori dan berkas/gambar.
    for node in list(code.ifilter_wikilinks(recursive=True)):
        title = str(node.title).strip().lower()

        if title.startswith((
            "file:",
            "berkas:",
            "image:",
            "gambar:",
            "category:",
            "kategori:",
        )):
            try:
                code.replace(node, "")
            except ValueError:
                pass

    # 5. Tangani markup gambar rusak.
    text = remove_malformed_file_fragments(str(code))
    code = mwparserfromhell.parse(text)

    semantic_templates = {
        "lang", "nowrap", "nobr", "small", "smaller",
        "big", "em", "strong", "quote", "sic",
        "en", "id", "nom", "increase",
    }

    informative_templates = {
        "desa", "kecamatan", "lahirmati",
        "birth date and age", "coord", "convert",
        "ipa", "alkitab", "fs player", "negara",
        "refdagri", "f1",
    }

    # 6. Proses template tingkat teratas satu kali saja.
    for node in list(code.filter_templates(recursive=False)):
        name = " ".join(str(node.name).strip().lower().split())

        try:
            if name in informative_templates:
                replacement = render_informative_template(node)
                code.replace(node, replacement)

            elif name in semantic_templates and node.params:
                replacement = plain_value(node.params[-1].value)
                code.replace(node, replacement)

            else:
                # Infobox, navigasi, sitasi, dan template lain dibuang.
                code.replace(node, "")

        except (ValueError, IndexError, TypeError):
            try:
                code.replace(node, "")
            except ValueError:
                pass

    # 7. Hapus kembali kategori/media yang mungkin tersisa.
    for node in list(code.ifilter_wikilinks(recursive=True)):
        title = str(node.title).strip().lower()

        if title.startswith((
            "file:",
            "berkas:",
            "image:",
            "gambar:",
            "category:",
            "kategori:",
        )):
            try:
                code.replace(node, "")
            except ValueError:
                pass

    # 8. Ubah wikilink biasa menjadi teks tampilannya.
    text = str(
        code.strip_code(
            normalize=True,
            collapse=True,
        )
    )

    # 9. Bersihkan sisa markup.
    text = re.sub(
        r"</?(?:br|hr)\s*/?>",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"\[\[|\]\]|\{\{|\}\}", " ", text)

    text = re.sub(
        r"\b(?:Berkas|File|Image|Gambar)\s*:",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    text = remove_table_syntax(text)

    return normalize(text)
def extract_page(page):
    title = normalize(find_text(page, "title"))
    namespace = find_text(page, "ns")

    if namespace != "0":
        return None

    if page.find("{*}redirect") is not None:
        return None

    page_id = find_text(page, "id")
    revision = page.find("{*}revision")

    if revision is None:
        return None

    revision_id = find_text(revision, "id")
    timestamp = find_text(revision, "timestamp")
    text_node = revision.find("{*}text")

    if text_node is None:
        return None

    raw_text = text_node.text or ""

    if (
        not title
        or not raw_text
        or len(raw_text) > MAX_ARTICLE_CHARS
    ):
        return None

    try:
        clean_text = clean_wikitext(raw_text)
    except Exception as error:
        print("CLEANING ERROR:", title, str(error)[:150])
        return None

    if len(clean_text) < MIN_TEXT_LENGTH:
        return None

    contributor = revision.find("{*}contributor")

    username = (
        find_text(contributor, "username")
        if contributor is not None else ""
    )

    contributor_id = (
        find_text(contributor, "id")
        if contributor is not None else ""
    )

    digest = hashlib.sha256(
        clean_text.encode("utf-8")
    ).hexdigest()

    return {
        "title": title,
        "text": clean_text,
        "url": (
            "https://id.wikipedia.org/wiki/"
            + quote(title.replace(" ", "_"))
        ),
        "language": "id",
        "source": "Wikipedia idwiki dump 2026-11-01",
        "source_dump": SOURCE.name,
        "cleaning_version": "v8",
        "page_id": page_id,
        "revision_id": revision_id,
        "revision_timestamp": timestamp,
        "contributor_username": username,
        "contributor_id": contributor_id,
        "attribution_note": (
            "Only current-revision contributor metadata is retained; "
            "this is not a complete contributor history."
        ),
        "license_note": (
            "Wikipedia content may be available under CC BY-SA "
            "and/or GFDL; verify applicable terms and attribution "
            "requirements before redistribution."
        ),
        "sha256": digest,
    }



def _fsync_directory(path):
    directory_fd = os.open(
        path,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest_atomic(path, temporary_path, manifest):
    payload = (
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")

    with temporary_path.open("xb") as out:
        out.write(payload)
        out.flush()
        os.fsync(out.fileno())

    os.replace(temporary_path, path)
    _fsync_directory(path.parent)



def validate_dataset(output_path, manifest_path=None, *, allow_partial=False):
    """Validate a published JSONL dataset against its manifest."""
    output_path = Path(output_path)

    if manifest_path is None:
        manifest_path = output_path.with_suffix(".manifest.json")
    else:
        manifest_path = Path(manifest_path)

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}"
        )

    if not output_path.is_file():
        raise FileNotFoundError(
            f"Dataset output not found: {output_path}"
        )

    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Dataset manifest is not valid UTF-8 JSON") from error

    if not isinstance(manifest, dict):
        raise ValueError("Dataset manifest must be a JSON object")

    if manifest.get("manifest_version") != 1:
        raise ValueError("Unsupported dataset manifest version")

    status = manifest.get("dataset_status")
    if status not in {"complete", "partial"}:
        raise ValueError("Invalid dataset status")

    if status == "partial" and not allow_partial:
        raise ValueError(
            "Partial dataset rejected; pass allow_partial=True explicitly"
        )

    output = manifest.get("output")
    if not isinstance(output, dict):
        raise ValueError("Manifest output section is missing or invalid")

    if output.get("filename") != output_path.name:
        raise ValueError("Manifest output filename does not match")

    if output.get("format") != "jsonl":
        raise ValueError("Unsupported dataset format")

    if output.get("encoding") != "utf-8":
        raise ValueError("Unsupported dataset encoding")

    expected_size = output.get("size_bytes")
    if (
        not isinstance(expected_size, int)
        or isinstance(expected_size, bool)
        or expected_size < 0
    ):
        raise ValueError("Invalid manifest output size")

    expected_hash = output.get("sha256")
    if (
        not isinstance(expected_hash, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
    ):
        raise ValueError("Invalid manifest SHA-256")

    actual_size = output_path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"Dataset size mismatch: expected {expected_size}, "
            f"got {actual_size}"
        )

    actual_hash = _sha256_file(output_path)
    if actual_hash != expected_hash:
        raise ValueError("Dataset SHA-256 mismatch")

    return manifest


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source not found: {SOURCE}")

    manifest_path = OUTPUT.with_suffix(".manifest.json")
    temporary_manifest = manifest_path.with_suffix(
        manifest_path.suffix + ".tmp"
    )

    for existing in (
        OUTPUT,
        TEMP_OUTPUT,
        manifest_path,
        temporary_manifest,
    ):
        if existing.exists():
            raise FileExistsError(
                f"Existing artifact preserved; inspect first: {existing}"
            )

    if (
        not isinstance(MAX_DOCUMENTS, int)
        or isinstance(MAX_DOCUMENTS, bool)
        or MAX_DOCUMENTS <= 0
        or not isinstance(MAX_OUTPUT_BYTES, int)
        or isinstance(MAX_OUTPUT_BYTES, bool)
        or MAX_OUTPUT_BYTES <= 0
    ):
        raise ValueError("Document and output limits must be positive integers")

    source_stat = SOURCE.stat()
    started_at = datetime.now(timezone.utc).isoformat()

    with bz2.open(SOURCE, "rb") as compressed:
        header = compressed.read(100_000).lower()

    if (
        b"<dbname>idwiki</dbname>" not in header
        or b"https://id.wikipedia.org/" not in header
    ):
        raise RuntimeError(
            "Source identity check failed. Expected Indonesian Wikipedia."
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    documents = 0
    skipped = 0
    pages_seen = 0
    output_bytes = 0
    stop_reason = "end_of_dump"

    try:
        with bz2.open(SOURCE, "rb") as compressed:
            with TEMP_OUTPUT.open("x", encoding="utf-8") as out:
                context = ET.iterparse(
                    compressed,
                    events=("start", "end"),
                )
                root = None

                for event, element in context:
                    if event == "start":
                        if root is None:
                            root = element
                        continue

                    if not element.tag.endswith("page"):
                        continue

                    pages_seen += 1

                    try:
                        record = extract_page(element)

                        if record is None:
                            skipped += 1
                        else:
                            document_key = (
                                record["page_id"],
                                record["revision_id"],
                            )

                            if document_key in seen:
                                skipped += 1
                            else:
                                line = json.dumps(
                                    record,
                                    ensure_ascii=False,
                                ) + "\n"

                                encoded_size = len(line.encode("utf-8"))

                                if output_bytes + encoded_size > MAX_OUTPUT_BYTES:
                                    stop_reason = "max_output_bytes"
                                else:
                                    out.write(line)
                                    seen.add(document_key)
                                    documents += 1
                                    output_bytes += encoded_size

                                    if documents % 100 == 0:
                                        print(
                                            f"documents={documents}, "
                                            f"output_mb="
                                            f"{output_bytes / 1024 / 1024:.2f}"
                                        )

                                    if documents >= MAX_DOCUMENTS:
                                        stop_reason = "max_documents"

                    except Exception as error:
                        skipped += 1
                        print("PAGE ERROR:", str(error)[:200])

                    element.clear()
                    if root is not None:
                        root.clear()

                    if stop_reason != "end_of_dump":
                        break

                out.flush()
                os.fsync(out.fileno())

        # Publish JSONL before its manifest.
        os.replace(TEMP_OUTPUT, OUTPUT)
        _fsync_directory(OUTPUT.parent)

        output_digest = _sha256_file(OUTPUT)
        completed_at = datetime.now(timezone.utc).isoformat()

        manifest = {
            "manifest_version": 1,
            "dataset_status": (
                "complete" if stop_reason == "end_of_dump" else "partial"
            ),
            "stop_reason": stop_reason,
            "source": {
                "filename": SOURCE.name,
                "size_bytes": source_stat.st_size,
                "modified_time": datetime.fromtimestamp(
                    source_stat.st_mtime,
                    timezone.utc,
                ).isoformat(),
                "expected_wiki": "idwiki",
            },
            "cleaning_version": "v8",
            "started_at": started_at,
            "completed_at": completed_at,
            "pages_seen": pages_seen,
            "documents": documents,
            "skipped": skipped,
            "output": {
                "filename": OUTPUT.name,
                "size_bytes": output_bytes,
                "sha256": output_digest,
                "format": "jsonl",
                "encoding": "utf-8",
            },
            "limits": {
                "max_documents": MAX_DOCUMENTS,
                "max_output_bytes": MAX_OUTPUT_BYTES,
                "max_article_chars": MAX_ARTICLE_CHARS,
                "min_text_length": MIN_TEXT_LENGTH,
            },
            "deduplication": "page_id_and_revision_id",
        }

        _write_manifest_atomic(
            manifest_path,
            temporary_manifest,
            manifest,
        )

    except Exception:
        if TEMP_OUTPUT.exists():
            print("PROCESS FAILED. Temporary JSONL preserved:", TEMP_OUTPUT)
        elif OUTPUT.exists() and not manifest_path.exists():
            print(
                "JSONL PUBLISHED WITHOUT MANIFEST; "
                "dataset is not yet validated:",
                OUTPUT,
            )

        if temporary_manifest.exists():
            print("Temporary manifest preserved:", temporary_manifest)
        raise

    print("\n=== EXTRACTION COMPLETE ===")
    print("Dataset status:", manifest["dataset_status"])
    print("Stop reason:", stop_reason)
    print("Pages seen:", pages_seen)
    print("Documents:", documents)
    print("Skipped:", skipped)
    print("Output bytes:", output_bytes)
    print("Output SHA-256:", output_digest)
    print("Output:", OUTPUT)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
