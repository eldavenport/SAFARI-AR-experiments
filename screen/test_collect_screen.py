import pandas as pd

from collect_screen import choose


def test_quota_per_region_in_candidate_order():
    s = pd.DataFrame({"case": list("abcdefghij"),
                      "era5_region": ["west"] * 4 + ["central"] * 3 + ["east"] * 3,
                      "valid": [True, False, True, True, True, True, False, False, True, True]})
    out = choose(s, n=5)          # quotas 2 / 2 / 1
    assert list(out.case) == ["a", "c", "e", "f", "i"]


def test_short_region_is_reported_not_filled_from_others(capsys):
    s = pd.DataFrame({"case": list("abcd"), "era5_region": ["west", "west", "central", "east"],
                      "valid": [True, True, True, False]})
    out = choose(s, n=3)          # quotas 1 / 1 / 1; east has no valid case and is not filled from the west
    assert list(out.case) == ["a", "c"]
    assert "fewer valid cases" in capsys.readouterr().out


def test_screen_of_another_era5_ar_with_the_same_peak_time_is_not_used(tmp_path):
    import json

    from collect_screen import load_screen
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "screen.json").write_text(json.dumps(dict(case="c", era5_region="east", era5_peak_ivt=820.25,
                                                                valid=True)))
    assert load_screen(dict(id="c", era5_region="east", era5_peak_ivt=820.25), tmp_path)["valid"]
    other = load_screen(dict(id="c", era5_region="west", era5_peak_ivt=857.37), tmp_path)
    assert not other["valid"] and other["era5_region"] == "west" and other["reason"] == "no screen result"
    assert not load_screen(dict(id="d", era5_region="west", era5_peak_ivt=1.0), tmp_path)["valid"]
