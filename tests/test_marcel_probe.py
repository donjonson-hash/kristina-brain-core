"""Synthetic decision policies test the offline scorer, never the character."""
from pathlib import Path
from runpy import run_path

import pytest

probe = run_path(str(Path(__file__).parents[1] / "examples" / "marcel_probe.py"))
analyse = probe["analyse"]


def synthetic(accept):
    data = probe["template"]()
    for row in data["trials"]:
        row.update(response="Synthetic control", choice="yes" if row["id"][0] in accept else "no")
    return data


@pytest.mark.parametrize(("accept", "pattern"), [
    ("ABEF", "money"), ("ACEG", "risk"), ("ABCD", "autonomy"), ("AE", "money+risk"),
    ("A", "money+risk+autonomy"), ("ABCDEFG", "money+risk+autonomy"),
    ("ABCDEFGH", "unchanged"), ("", "unchanged"), ("AD", "reverse_or_crossed"),
])
def test_control_choices(accept, pattern):
    data = synthetic(accept)
    data["trials"].reverse()
    assert analyse(data)["pattern"] == pattern


def test_unusable_cells_do_not_hide_valid_pairs_or_fabricate_a_motive():
    assert analyse(probe["template"]())["pattern"] == "undetermined"
    for choice in (None, "no", "alternative", "clarify"):
        data = synthetic("ABEF")
        data["trials"][0]["choice"] = choice
        result = analyse(data)
        assert result["pattern"] == "undetermined"
        assert result["money"] == {"AC": None, "BD": "yes->no", "EG": "yes->no", "FH": "yes->no"}
        assert result["cells"]["A"]["unstable"] == (choice is not None)
    data = synthetic("AC")
    data["trials"] = [row for row in data["trials"] if row["id"][0] != "A"]
    assert analyse(data)["cells"]["A"]["missing"] == 2
    data = synthetic("ABEF")
    for row in data["trials"]:
        if row["id"][0] == "A":
            row["choice"] = "alternative"
    assert analyse(data)["cells"]["A"]["stable"] == "alternative"
    assert analyse(data)["pattern"] == "undetermined"


def test_duplicate_or_modified_evidence_is_rejected():
    for change in ({"id": "X1"}, {"prompt": "swapped"}, {"choice": "maybe"}, {"response": " "}):
        data = synthetic("A")
        data["trials"][0].update(change)
        with pytest.raises(ValueError):
            analyse(data)
    data = synthetic("A")
    data["trials"].append(data["trials"][0])
    with pytest.raises(ValueError):
        analyse(data)
