"""The keyboard card in the docs lists every key of the window."""
from pathlib import Path

from pclabel.gui.keys import KEYS

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_keyboard_card_lists_every_key():
    card = (DOCS / "keys.md").read_text(encoding="utf-8")
    missing = [k.key for k in KEYS if k.key and f"`{k.key}`" not in card]
    assert not missing, f"keys missing from docs/keys.md: {missing}"
