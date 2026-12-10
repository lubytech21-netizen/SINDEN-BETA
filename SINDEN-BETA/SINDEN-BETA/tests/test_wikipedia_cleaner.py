import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "prepare_wikipedia_v8.py"
)

SPEC = importlib.util.spec_from_file_location(
    "sinden_wikipedia_v8", SCRIPT_PATH
)
assert SPEC is not None and SPEC.loader is not None

WIKIPEDIA_V8 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = WIKIPEDIA_V8
SPEC.loader.exec_module(WIKIPEDIA_V8)

clean_wikitext = WIKIPEDIA_V8.clean_wikitext


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Awal <ref name=banjojstor></ref> akhir", "Awal akhir"),
        ("Awal <ref name=banjojstor/> akhir", "Awal akhir"),
        ("Awal <ref name='banjojstor'>isi referensi</ref> akhir", "Awal akhir"),
        ("Awal <ref_name=banjojstor/> akhir", "Awal akhir"),
        (
            "Kalimat awal <ref name=x>referensi</ref> kalimat akhir",
            "Kalimat awal kalimat akhir",
        ),
    ],
)
def test_reference_cleanup(raw, expected):
    assert clean_wikitext(raw) == expected


def test_reference_tags_do_not_leak():
    raw = (
        "Awal <ref name=banjojstor></ref> "
        "tengah <ref name=x/> akhir"
    )
    result = clean_wikitext(raw)

    assert "<ref" not in result.lower()
    assert "banjojstor" not in result.lower()
    assert "Awal" in result
    assert "tengah" in result
    assert "akhir" in result


def test_normal_article_text_is_preserved():
    raw = (
        "Indonesia memiliki banyak pulau. "
        "<ref name=x>referensi eksternal</ref> "
        "Wilayahnya terbentang luas."
    )
    result = clean_wikitext(raw)

    assert "Indonesia memiliki banyak pulau." in result
    assert "Wilayahnya terbentang luas." in result
    assert "referensi eksternal" not in result


@pytest.mark.parametrize(
    ("name", "raw", "expected"),
    [
        (
            "plain_text",
            "Jakarta adalah ibu kota Indonesia.",
            "Jakarta adalah ibu kota Indonesia.",
        ),
        (
            "wikilink",
            "Kota [[Bandung]] berada di Jawa Barat.",
            "Kota Bandung berada di Jawa Barat.",
        ),
        (
            "category",
            "Artikel Indonesia [[Kategori:Geografi Indonesia]]",
            "Artikel Indonesia",
        ),
        (
            "file",
            "Foto [[Berkas:Jakarta.jpg|thumb|Jakarta]] kota.",
            "Foto kota.",
        ),
        (
            "informative_template",
            "Penduduk {{convert|100|km|mi}} dari pusat.",
            "Penduduk 100 km dari pusat.",
        ),
        (
            "reference",
            "Fakta penting<ref>Sumber rahasia</ref> tetap ada.",
            "Fakta penting tetap ada.",
        ),
        (
            "escaped_reference",
            "Awal &lt;ref name=test&gt;Sumber&lt;/ref&gt; Akhir",
            "Awal Akhir",
        ),
        (
            "self_closing_reference",
            "Awal<ref name=test/> Akhir",
            "Awal Akhir",
        ),
        (
            "html_comment",
            "Awal<!--komentar rahasia--> Akhir",
            "Awal Akhir",
        ),
    ],
)
def test_wikipedia_v8_regression_cases(name, raw, expected):
    result = clean_wikitext(raw)
    assert result == expected, f"{name}: {result!r}"


def _write_synthetic_wikipedia_dump(
    path, page_count=2, identical_content=False
):
    import bz2

    article_text = "Indonesia memiliki wilayah dan sejarah yang beragam. " * 8
    pages = []

    for index in range(1, page_count + 1):
        unique_suffix = (
            ""
            if identical_content
            else f" Artikel nomor {index} memiliki isi berbeda untuk menguji deduplikasi."
        )
        pages.append(
            f"""<page>
<title>Artikel Uji {index}</title>
<ns>0</ns>
<id>{index}</id>
<revision>
<id>{index + 100}</id>
<timestamp>2026-11-01T00:00:00Z</timestamp>
<text>{article_text}{unique_suffix}</text>
</revision>
</page>"""
        )

    xml = (
        "<mediawiki><siteinfo><dbname>idwiki</dbname>"
        "<base>https://id.wikipedia.org/</base></siteinfo>"
        + "".join(pages)
        + "</mediawiki>"
    )
    path.write_bytes(bz2.compress(xml.encode("utf-8")))


def test_wikipedia_v8_streams_multiple_pages(tmp_path, monkeypatch):
    import json

    source = tmp_path / "synthetic-idwiki.xml.bz2"
    output = tmp_path / "processed" / "pilot.jsonl"
    temporary = output.with_suffix(".jsonl.tmp")

    _write_synthetic_wikipedia_dump(source, page_count=2)

    monkeypatch.setattr(WIKIPEDIA_V8, "SOURCE", source)
    monkeypatch.setattr(WIKIPEDIA_V8, "OUTPUT", output)
    monkeypatch.setattr(WIKIPEDIA_V8, "TEMP_OUTPUT", temporary)
    monkeypatch.setattr(WIKIPEDIA_V8, "MAX_DOCUMENTS", 100)

    WIKIPEDIA_V8.main()

    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]

    assert len(records) == 2
    assert [r["title"] for r in records] == [
        "Artikel Uji 1",
        "Artikel Uji 2",
    ]
    assert not temporary.exists()


def test_wikipedia_v8_preserves_temp_file_on_malformed_xml(
    tmp_path, monkeypatch
):
    import bz2
    import xml.etree.ElementTree as ET

    source = tmp_path / "malformed-idwiki.xml.bz2"
    output = tmp_path / "processed" / "pilot.jsonl"
    temporary = output.with_suffix(".jsonl.tmp")

    malformed_xml = (
        "<mediawiki><siteinfo><dbname>idwiki</dbname>"
        "<base>https://id.wikipedia.org/</base></siteinfo><page>"
    )
    source.write_bytes(bz2.compress(malformed_xml.encode("utf-8")))

    monkeypatch.setattr(WIKIPEDIA_V8, "SOURCE", source)
    monkeypatch.setattr(WIKIPEDIA_V8, "OUTPUT", output)
    monkeypatch.setattr(WIKIPEDIA_V8, "TEMP_OUTPUT", temporary)

    with pytest.raises(ET.ParseError):
        WIKIPEDIA_V8.main()

    assert not output.exists()
    assert temporary.exists()


def test_wikipedia_v8_manifest_complete(tmp_path, monkeypatch):
    import hashlib
    import json

    source = tmp_path / "synthetic-idwiki.xml.bz2"
    output = tmp_path / "processed" / "pilot.jsonl"
    manifest_path = output.with_suffix(".manifest.json")

    _write_synthetic_wikipedia_dump(source, page_count=2)

    monkeypatch.setattr(WIKIPEDIA_V8, "SOURCE", source)
    monkeypatch.setattr(WIKIPEDIA_V8, "OUTPUT", output)
    monkeypatch.setattr(
        WIKIPEDIA_V8,
        "TEMP_OUTPUT",
        output.with_suffix(".jsonl.tmp"),
    )
    monkeypatch.setattr(WIKIPEDIA_V8, "MAX_DOCUMENTS", 100)

    WIKIPEDIA_V8.main()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_hash = hashlib.sha256(output.read_bytes()).hexdigest()

    assert manifest["dataset_status"] == "complete"
    assert manifest["stop_reason"] == "end_of_dump"
    assert manifest["pages_seen"] == 2
    assert manifest["documents"] == 2
    assert manifest["output"]["sha256"] == actual_hash
    assert manifest["output"]["size_bytes"] == output.stat().st_size
    assert manifest["cleaning_version"] == "v8"


def test_wikipedia_v8_manifest_max_documents(tmp_path, monkeypatch):
    import json

    source = tmp_path / "synthetic-idwiki.xml.bz2"
    output = tmp_path / "processed" / "pilot.jsonl"
    manifest_path = output.with_suffix(".manifest.json")

    _write_synthetic_wikipedia_dump(source, page_count=2)

    monkeypatch.setattr(WIKIPEDIA_V8, "SOURCE", source)
    monkeypatch.setattr(WIKIPEDIA_V8, "OUTPUT", output)
    monkeypatch.setattr(
        WIKIPEDIA_V8,
        "TEMP_OUTPUT",
        output.with_suffix(".jsonl.tmp"),
    )
    monkeypatch.setattr(WIKIPEDIA_V8, "MAX_DOCUMENTS", 1)

    WIKIPEDIA_V8.main()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["dataset_status"] == "partial"
    assert manifest["stop_reason"] == "max_documents"
    assert manifest["pages_seen"] == 1
    assert manifest["documents"] == 1


def test_wikipedia_v8_manifest_max_output_bytes(tmp_path, monkeypatch):
    import json

    source = tmp_path / "synthetic-idwiki.xml.bz2"
    output = tmp_path / "processed" / "pilot.jsonl"
    manifest_path = output.with_suffix(".manifest.json")

    _write_synthetic_wikipedia_dump(source, page_count=2)

    monkeypatch.setattr(WIKIPEDIA_V8, "SOURCE", source)
    monkeypatch.setattr(WIKIPEDIA_V8, "OUTPUT", output)
    monkeypatch.setattr(
        WIKIPEDIA_V8,
        "TEMP_OUTPUT",
        output.with_suffix(".jsonl.tmp"),
    )
    monkeypatch.setattr(WIKIPEDIA_V8, "MAX_DOCUMENTS", 100)
    monkeypatch.setattr(WIKIPEDIA_V8, "MAX_OUTPUT_BYTES", 1)

    WIKIPEDIA_V8.main()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["dataset_status"] == "partial"
    assert manifest["stop_reason"] == "max_output_bytes"
    assert manifest["pages_seen"] == 1
    assert manifest["documents"] == 0
    assert output.read_bytes() == b""
    assert manifest["output"]["size_bytes"] == 0



def test_wikipedia_v8_keeps_distinct_pages_with_identical_text(
    tmp_path, monkeypatch
):
    import json

    source = tmp_path / "identical-idwiki.xml.bz2"
    output = tmp_path / "processed" / "pilot.jsonl"

    _write_synthetic_wikipedia_dump(
        source,
        page_count=2,
        identical_content=True,
    )

    monkeypatch.setattr(WIKIPEDIA_V8, "SOURCE", source)
    monkeypatch.setattr(WIKIPEDIA_V8, "OUTPUT", output)
    monkeypatch.setattr(
        WIKIPEDIA_V8,
        "TEMP_OUTPUT",
        output.with_suffix(".jsonl.tmp"),
    )
    monkeypatch.setattr(WIKIPEDIA_V8, "MAX_DOCUMENTS", 100)

    WIKIPEDIA_V8.main()

    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]

    assert len(records) == 2
    assert records[0]["page_id"] != records[1]["page_id"]
    assert records[0]["revision_id"] != records[1]["revision_id"]
    assert records[0]["sha256"] == records[1]["sha256"]


def test_wikipedia_v8_manifest_failure_preserves_unvalidated_jsonl(
    tmp_path, monkeypatch
):
    import pytest

    source = tmp_path / "synthetic-idwiki.xml.bz2"
    output = tmp_path / "processed" / "pilot.jsonl"
    manifest = output.with_suffix(".manifest.json")

    _write_synthetic_wikipedia_dump(source, page_count=2)

    monkeypatch.setattr(WIKIPEDIA_V8, "SOURCE", source)
    monkeypatch.setattr(WIKIPEDIA_V8, "OUTPUT", output)
    monkeypatch.setattr(
        WIKIPEDIA_V8,
        "TEMP_OUTPUT",
        output.with_suffix(".jsonl.tmp"),
    )

    def fail_manifest(*args, **kwargs):
        raise OSError("simulated manifest publication failure")

    monkeypatch.setattr(
        WIKIPEDIA_V8,
        "_write_manifest_atomic",
        fail_manifest,
    )

    with pytest.raises(OSError, match="simulated manifest"):
        WIKIPEDIA_V8.main()

    assert output.exists()
    assert not manifest.exists()

    original_bytes = output.read_bytes()

    with pytest.raises(FileExistsError):
        WIKIPEDIA_V8.main()

    assert output.read_bytes() == original_bytes
    assert not manifest.exists()



def _write_validation_fixture(tmp_path, *, status="complete"):
    import hashlib
    import json

    output = tmp_path / "pilot.jsonl"
    payload = (
        '{"title":"Artikel Uji","text":"Konten Wikipedia"}\\n'
    ).encode("utf-8")
    output.write_bytes(payload)

    manifest = {
        "manifest_version": 1,
        "dataset_status": status,
        "stop_reason": (
            "end_of_dump" if status == "complete" else "max_documents"
        ),
        "output": {
            "filename": output.name,
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "format": "jsonl",
            "encoding": "utf-8",
        },
    }

    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    return output, manifest_path, manifest


def test_wikipedia_v8_validate_dataset_complete(tmp_path):
    output, manifest_path, expected = _write_validation_fixture(tmp_path)

    actual = WIKIPEDIA_V8.validate_dataset(output)

    assert actual == expected
    assert manifest_path.exists()


def test_wikipedia_v8_validate_dataset_rejects_partial_by_default(
    tmp_path,
):
    output, _, _ = _write_validation_fixture(
        tmp_path,
        status="partial",
    )

    with pytest.raises(ValueError, match="Partial dataset rejected"):
        WIKIPEDIA_V8.validate_dataset(output)


def test_wikipedia_v8_validate_dataset_allows_partial_explicitly(
    tmp_path,
):
    output, _, _ = _write_validation_fixture(
        tmp_path,
        status="partial",
    )

    manifest = WIKIPEDIA_V8.validate_dataset(
        output,
        allow_partial=True,
    )

    assert manifest["dataset_status"] == "partial"


@pytest.mark.parametrize("mismatch", ["size", "sha256"])
def test_wikipedia_v8_validate_dataset_rejects_integrity_mismatch(
    tmp_path, mismatch
):
    import json

    output, manifest_path, manifest = _write_validation_fixture(tmp_path)

    if mismatch == "size":
        manifest["output"]["size_bytes"] += 1
    else:
        manifest["output"]["sha256"] = "0" * 64

    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    expected_error = (
        "size mismatch" if mismatch == "size" else "SHA-256 mismatch"
    )
    with pytest.raises(ValueError, match=expected_error):
        WIKIPEDIA_V8.validate_dataset(output)


def test_wikipedia_v8_validate_dataset_rejects_missing_manifest(
    tmp_path,
):
    output = tmp_path / "pilot.jsonl"
    output.write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="manifest"):
        WIKIPEDIA_V8.validate_dataset(output)


def test_wikipedia_v8_validate_dataset_rejects_corrupt_manifest(
    tmp_path,
):
    output = tmp_path / "pilot.jsonl"
    output.write_text("{}", encoding="utf-8")

    manifest = output.with_suffix(".manifest.json")
    manifest.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="valid UTF-8 JSON"):
        WIKIPEDIA_V8.validate_dataset(output)
