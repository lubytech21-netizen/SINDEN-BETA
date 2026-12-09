from sinden.cognition.reasoning import ReasoningEngine


def test_reasoning_reports_sufficient_evidence():
    report = ReasoningEngine().assess(
        ["source", "timestamp"],
        {"source": "database", "timestamp": "2026-12-07"},
    )
    assert report.sufficient is True
    assert report.missing == ()


def test_reasoning_reports_missing_evidence():
    report = ReasoningEngine().assess(
        ["source", "signature"],
        {"source": "database"},
    )
    assert report.sufficient is False
    assert report.missing == ("signature",)


def test_none_is_not_counted_as_available_evidence():
    report = ReasoningEngine().assess(["source"], {"source": None})
    assert report.sufficient is False
