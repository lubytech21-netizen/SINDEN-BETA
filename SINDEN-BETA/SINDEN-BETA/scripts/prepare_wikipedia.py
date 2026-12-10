import bz2
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

import mwparserfromhell

SOURCE = Path(
    "data/raw/idwiki-20261101-part1.xml-p1p1500000.bz2"
)
OUTPUT = Path("data/processed/idwiki_pilot.jsonl")

MAX_DOCUMENTS = 5000
MAX_OUTPUT_BYTES = 300 * 1024 * 1024
MIN_TEXT_LENGTH = 200
MAX_ARTICLE_CHARS = 500_000


def normalize(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_text(element, name):
    node = element.find(f"{{*}}{name}")
    return node.text.strip() if node is not None and node.text else ""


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
        parsed = mwparserfromhell.parse(raw_text)
        clean_text = normalize(
            parsed.strip_code(normalize=True, collapse=True)
        )
    except Exception:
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
        print("OUTPUT ALREADY EXISTS; preserving:", OUTPUT)
        print("No file was overwritten.")
        return

    # Verify that this is actually the Indonesian Wikipedia dump.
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
    output_bytes = 0
    reached_limit = False

    with bz2.open(SOURCE, "rb") as compressed:
        with OUTPUT.open("w", encoding="utf-8") as out:
            context = ET.iterparse(
                compressed,
                events=("start", "end")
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
                            ensure_ascii=False
                        ) + "\n"

                        encoded_size = len(line.encode("utf-8"))

                        if output_bytes + encoded_size > MAX_OUTPUT_BYTES:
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

                # Release page contents and references from the XML root.
                element.clear()
                if root is not None:
                    root.clear()

                if reached_limit:
                    break

    print("\nEXTRACTION FINISHED")
    print("Documents:", documents)
    print("Skipped:", skipped)
    print("Output bytes:", output_bytes)
    print("Reached limit:", reached_limit)
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
