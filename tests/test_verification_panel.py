"""The panel must distinguish a report, an intention and an actual observation."""
from kristina_brain.autonomous.panel import _verification


def test_sighting_and_plan_never_count_as_confirmation_and_a_miss_leaves_location_open():
    item = dict(document="letter", subject="book", previous="table", reported="drawer",
                seen=["private"], claims=["hidden"], reason="<script>")
    last = dict(verification=item)
    for status in ("aligned", "noticed", "planned", "waiting", "cancelled", "declined", "confirmed", "absent"):
        item["status"] = status
        html = _verification(last)
        assert "Проверка прочитанного" in html and "Письмо" in html and "Книга" in html
        assert "стол" in html and "ящик" in html
        assert ("Новый осмотр подтвердил" in html) == (status == "confirmed")
        assert ("Текущее место неизвестно" in html) == (status == "absent")
        assert not any(key in html for key in ("private", "hidden", "script"))
    item.update(status="waiting", reason="insufficient_reserve", spent=0)
    assert "недостаточно ресурса" in _verification(last)
