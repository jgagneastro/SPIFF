import pytest

from spiff import single_fit


def test_cli_forwards_no_masking_and_scipy_only(monkeypatch, capsys) -> None:
    captured = {}

    def fake_analyze_file(**kwargs):
        captured.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(single_fit, "analyze_file", fake_analyze_file)
    rc = single_fit.main(
        [
            "--fits",
            "synthetic.fits",
            "--ra",
            "1",
            "--dec",
            "2",
            "--scipy-only",
            "--no-masking",
            "--no-show",
            "--no-figures",
        ]
    )

    assert rc == 0
    assert captured["use_ultranest"] is False
    assert captured["no_masking"] is True
    assert "[summary]" in capsys.readouterr().out


def test_ultranest_is_optional_but_required_for_nested_sampling(monkeypatch) -> None:
    monkeypatch.setattr(single_fit, "ultranest", None)

    with pytest.raises(ImportError, match="scipy-only"):
        single_fit.analyze_file("synthetic.fits", 1.0, 2.0, use_ultranest=True)


def test_posterior_samples_are_ready_for_wcs_uncertainties() -> None:
    samples, weights = single_fit._posterior_samples_and_weights(
        {"posterior": {"samples": [[1.0, 0.1, -0.1]], "weights": [0.5]}}
    )

    assert samples is not None and samples.shape == (1, 3)
    assert weights is not None and weights.tolist() == [0.5]
