from sinden.cognition.reflection import ReflectionEngine


def test_reflection_passes_matching_result():
    report = ReflectionEngine().review(
        {"status": "ok", "count": 3},
        {"status": "ok", "count": 3, "extra": True},
    )
    assert report.passed is True
    assert report.missing == ()


def test_reflection_reports_mismatch_and_missing_fields():
    report = ReflectionEngine().review(
        {"status": "ok", "count": 3},
        {"status": "failed", "extra": True},
    )
    assert report.passed is False
    assert report.missing == ("count",)
    assert report.mismatched["status"]["actual"] == "failed"
