import bz2
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET

from pathlib import Path
from urllib.parse import quote

import mwparserfromhell


SOURCE = Path(
    "data/raw/idwiki-20261101-part1.xml-p1p1500000.bz2"
)

OUTPUT = Path("data/processed/idwiki_pilot_v7.jsonl")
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
        "cleaning_version": "v7",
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


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source not found: {SOURCE}")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; preserving it: {OUTPUT}"
        )

    if TEMP_OUTPUT.exists():
        raise FileExistsError(
            f"Temporary output already exists; inspect it first: "
            f"{TEMP_OUTPUT}"
        )

    with bz2.open(SOURCE, "rb") as compressed:
        header = compressed.read(100_000).lower()

    if (
        b"<dbname>idwiki</dbname>" not in header
        or b"https://id.wikipedia.org/" not in header
    ):
        raise RuntimeError(
            "Source identity check failed. "
            "Expected Indonesian Wikipedia."
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    documents = 0
    skipped = 0
    output_bytes = 0
    reached_limit = False

    try:
        with bz2.open(SOURCE, "rb") as compressed:
            with TEMP_OUTPUT.open("w", encoding="utf-8") as out:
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

                    try:
                        record = extract_page(element)

                        if record is None:
                            skipped += 1

                        elif record["sha256"] in seen:
                            skipped += 1

                        else:
                            line = json.dumps(
                                record,
                                ensure_ascii=False,
                            ) + "\n"

                            encoded_size = len(
                                line.encode("utf-8")
                            )

                            if (
                                output_bytes + encoded_size
                                > MAX_OUTPUT_BYTES
                            ):
                                reached_limit = True
                            else:
                                out.write(line)
                                seen.add(record["sha256"])
                                documents += 1
                                output_bytes += encoded_size

                                if documents % 100 == 0:
                                    print(
                                        f"documents={documents}, "
                                        f"output_mb="
                                        f"{output_bytes / 1024 / 1024:.2f}"
                                    )

                                if documents >= MAX_DOCUMENTS:
                                    reached_limit = True

                    except Exception as error:
                        skipped += 1
                        print("PAGE ERROR:", str(error)[:200])

                    element.clear()

                    if reached_limit:
                        break

        # Hanya publikasikan output setelah proses selesai.
        os.replace(TEMP_OUTPUT, OUTPUT)

    except Exception:
        print(
            "PROCESS FAILED. Temporary output preserved for inspection:",
            TEMP_OUTPUT,
        )
        raise

    print("\n=== EXTRACTION COMPLETE ===")
    print("Cleaner version:", "v7")
    print("Documents:", documents)
    print("Skipped:", skipped)
    print("Output bytes:", output_bytes)
    print("Output MB:", round(output_bytes / 1024 / 1024, 2))
    print("Reached limit:", reached_limit)
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
