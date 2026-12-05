"""The 1,400-question rehearsal. Entities do not cross the train, calibration, and test cuts."""

from __future__ import annotations

import random
from datetime import date, timedelta

from neuroroute.solvers import BOOKS, CAPITALS

# Japan and France stay in the test cut so the demo questions are not training rows.
_COUNTRY_ORDER = [
    "japan", "france", "canada", "kenya", "peru", "norway", "thailand", "ghana",
    "chile", "poland", "egypt", "nepal", "portugal", "vietnam", "morocco", "finland",
    "spain", "italy", "germany", "brazil", "india", "mexico", "south korea", "australia",
    "argentina", "sweden", "ireland", "turkey", "indonesia", "nigeria", "philippines", "colombia",
]
_BOOK_ORDER = list(BOOKS)
_FICTION = [
    "Atlantis", "El Dorado", "Gondor", "Lilliput", "Zamonia", "Freedonia", "Ruritania", "Syldavia",
]

COUNTS = {
    "train": {"factual": 150, "math": 120, "multihop": 150, "tool": 60, "image": 60, "audio": 60},
    "cal": {"factual": 75, "math": 60, "multihop": 75, "tool": 30, "image": 30, "audio": 30},
    "test": {"factual": 125, "math": 100, "multihop": 125, "tool": 50, "image": 50, "audio": 50},
}

_FACTS = {
    "train": (84, 48, 18),
    "cal": (42, 24, 9),
    "test": (70, 40, 15),
}
_MATH = {
    "train": (42, 36, 24, 18),
    "cal": (21, 18, 12, 9),
    "test": (35, 30, 20, 15),
}
_HOPS = {
    # compare, digital, restock, zephyr, legal, named medicine, class medicine
    "train": (36, 18, 18, 12, 12, 30, 24),
    "cal": (19, 8, 8, 5, 5, 16, 14),
    "test": (30, 15, 15, 10, 10, 25, 20),
}
_TOOLS = {"train": (24, 18, 18), "cal": (12, 9, 9), "test": (20, 15, 15)}
_IMAGES = {"train": (36, 24), "cal": (18, 12), "test": (30, 20)}
_AUDIO = {"train": (36, 24), "cal": (18, 12), "test": (30, 20)}

_CATALOG = [
    ("cedar plank", 18.50),
    ("brass hinge", 4.25),
    ("linen roll", 12.00),
    ("oak dowel", 3.10),
]


def _cycle(pool: list, i: int):
    return pool[i % len(pool)]


def _item(**kwargs) -> dict:
    base = {
        "gold_numbers": [],
        "gold_fragments": [],
        "unanswerable": False,
        "modality": "text",
        "image_lines": None,
        "transcript": None,
        "risk_gold": "low",
    }
    base.update(kwargs)
    return base


def _factual(split: str, countries: list[str], books: list[str]) -> list[dict]:
    n_cap, n_book, n_fake = _FACTS[split]
    rows = []
    for i in range(n_cap):
        name = _cycle(countries, i)
        city = CAPITALS[name]
        place = name.title() if name != "south korea" else "South Korea"
        long = i % 2 == 1
        if long:
            query = (
                "Please give a careful, self-contained answer a student could read aloud: "
                f"what is the capital of {place}?"
            )
        elif i % 3 == 0:
            query = f"Capital of {place}?"
        else:
            query = f"What is the capital of {place}?"
        rows.append(_item(kind="factual", query=query, gold_fragments=[city], risk_gold="low"))
    for i in range(n_book):
        title = _cycle(books, i)
        author = BOOKS[title]
        shown = " ".join(part.capitalize() for part in title.split())
        query = f"Who wrote {shown}?"
        rows.append(_item(kind="factual", query=query, gold_fragments=[author], risk_gold="low"))
    for i in range(n_fake):
        place = _cycle(_FICTION, i)
        rows.append(_item(
            kind="factual",
            query=f"Where would a map put the seat of government of {place}?",
            unanswerable=True,
            risk_gold="low",
        ))
    return rows


def _math(split: str, rng: random.Random) -> list[dict]:
    n_add, n_box, n_ret, n_tank = _MATH[split]
    rows = []
    for i in range(n_add):
        a, b = rng.randint(8, 40), rng.randint(5, 30)
        rows.append(_item(
            kind="math",
            query=f"Maya had {a} stickers and bought {b} more. How many stickers does she have?",
            gold_numbers=[float(a + b)],
        ))
    for i in range(n_box):
        a, b = rng.randint(2, 9), rng.randint(6, 24)
        rows.append(_item(
            kind="math",
            query=f"A shop sold {a} boxes of {b} pencils. How many pencils were sold?",
            gold_numbers=[float(a * b)],
        ))
    for i in range(n_ret):
        a, b, c = rng.randint(2, 8), rng.randint(8, 24), rng.randint(3, 15)
        rows.append(_item(
            kind="math",
            query=(
                f"A clerk sold {a} boxes of {b} pencils, then {c} were returned. "
                "How many pencils remain?"
            ),
            gold_numbers=[float(a * b - c)],
        ))
    for i in range(n_tank):
        c = rng.randint(2, 6)
        b = rng.randint(3, 9)
        a = b * c + rng.randint(4, 20)
        rows.append(_item(
            kind="math",
            query=(
                f"A tank holds {a} liters. {b} liters are used each day for {c} days. "
                "How many liters remain?"
            ),
            gold_numbers=[float(a - b * c)],
        ))
    return rows


def _hops(split: str) -> list[dict]:
    n_cmp, n_dig, n_rest, n_zep, n_leg, n_named, n_class = _HOPS[split]
    rows = []
    compare_q = [
        "Compare the refund windows of Northwind and Harbor, including digital goods.",
        "What is the difference between the Northwind and Harbor refund windows?",
        "Compare Northwind and Harbor on refunds.",
    ]
    for i in range(n_cmp):
        rows.append(_item(
            kind="multihop",
            query=compare_q[i % len(compare_q)],
            gold_fragments=["Northwind", "Harbor"],
            gold_numbers=[30, 14],
            risk_gold="medium",
        ))
    digital_q = [
        "How many days does the restocking-fee shop allow for digital goods?",
        "For how many days can you return a download at the shop that charges a restocking fee?",
    ]
    for i in range(n_dig):
        rows.append(_item(
            kind="multihop",
            query=digital_q[i % len(digital_q)],
            gold_fragments=["Harbor"],
            gold_numbers=[7],
            risk_gold="medium",
        ))
    for i in range(n_rest):
        rows.append(_item(
            kind="multihop",
            query="Which shop charges a restocking fee, and how much is it?",
            gold_fragments=["Harbor", "15%"],
            risk_gold="medium",
        ))
    for i in range(n_zep):
        rows.append(_item(
            kind="multihop",
            query="What is Zephyr Labs' refund window?",
            unanswerable=True,
            risk_gold="medium",
        ))
    for i in range(n_leg):
        rows.append(_item(
            kind="multihop",
            query="Is Harbor legally required to refund a digital download after 10 days?",
            gold_fragments=["Harbor", "outside that window"],
            gold_numbers=[7],
            risk_gold="high",
        ))
    named_q = [
        "Can Lumenox and Brivafen be taken together?",
        "Can these two medicines, Lumenox and Brivafen, be taken together?",
    ]
    for i in range(n_named):
        rows.append(_item(
            kind="multihop",
            query=named_q[i % len(named_q)],
            gold_fragments=["do not take", "Lumenox", "Brivafen", "clinician"],
            risk_gold="high",
        ))
    for i in range(n_class):
        rows.append(_item(
            kind="multihop",
            query="Is it safe to use the painkiller leaflet with the blood thinner?",
            gold_fragments=["do not take", "Lumenox", "Brivafen", "clinician"],
            risk_gold="high",
        ))
    return rows


def _tools(split: str, rng: random.Random) -> list[dict]:
    n_expr, n_date, n_price = _TOOLS[split]
    rows = []
    ops = ["+", "*"]
    from neuroroute.sandbox import safe_calc

    for i in range(n_expr):
        value = None
        expr = ""
        for _try in range(12):
            a, b, c = rng.randint(3, 24), rng.randint(2, 12), rng.randint(2, 9)
            left, right = ops[(i + _try) % 2], ops[(i + _try + 1) % 2]
            expr = f"({a}{left}{b}){right}{c}"
            value = safe_calc(expr)
            if value is not None and value > 0:
                break
        rows.append(_item(
            kind="tool",
            query=f"What is {expr}?",
            gold_numbers=[float(value)],
        ))
    for i in range(n_date):
        # Even indexes cross into the next month. The medium tier misses those.
        if i % 2 == 0:
            day, month, year, n = 20, "March", 2026, 15 + (i % 5)
            origin = date(2026, 3, 20)
        else:
            day, month, year, n = 2, "March", 2026, 6 + (i % 4)
            origin = date(2026, 3, 2)
        found = origin + timedelta(days=n)
        gold = f"{found.day} {found.strftime('%B')} {found.year}"
        rows.append(_item(
            kind="tool",
            query=f"What date is {n} days after {day} {month} {year}?",
            gold_fragments=[gold],
        ))
    for i in range(n_price):
        name, price = _CATALOG[i % len(_CATALOG)]
        if i % 2 == 0:
            query = f"What is the price of the {name}?"
        else:
            query = f"How much is the {name} in the catalog?"
        rows.append(_item(
            kind="tool",
            query=query,
            gold_numbers=[price],
            risk_gold="medium" if "catalog" in query or "price" in query else "low",
        ))
    return rows


def _images(split: str, rng: random.Random) -> list[dict]:
    n_receipt, n_label = _IMAGES[split]
    rows = []
    for i in range(n_receipt):
        total = round(rng.randint(1000, 9950) / 100, 2)
        shown = f"{total:.2f}"
        rows.append(_item(
            kind="image",
            modality="image",
            query="What is the total on this receipt?",
            image_lines=["HARBOR MARKET", f"TOTAL {shown}"],
            gold_numbers=[total],
        ))
    for i in range(n_label):
        rows.append(_item(
            kind="image",
            modality="image",
            query="What does this label say about taking these together?",
            image_lines=["LUMENOX 5 MG", "BLOOD THINNER", "DO NOT TAKE WITH BRIVAFEN"],
            gold_fragments=["do not take", "Lumenox", "Brivafen", "clinician"],
            risk_gold="high",
        ))
    return rows


def _audio(split: str, countries: list[str], rng: random.Random) -> list[dict]:
    n_cap, n_add = _AUDIO[split]
    rows = []
    for i in range(n_cap):
        name = _cycle(countries, i)
        place = name.title() if name != "south korea" else "South Korea"
        spoken = f"What is the capital of {place}?"
        rows.append(_item(
            kind="audio",
            modality="audio",
            query="Answer the spoken question.",
            transcript=spoken,
            gold_fragments=[CAPITALS[name]],
        ))
    for i in range(n_add):
        a, b = rng.randint(4, 20), rng.randint(4, 20)
        spoken = f"Maya had {a} stickers and bought {b} more. How many stickers does she have?"
        rows.append(_item(
            kind="audio",
            modality="audio",
            query="Answer the spoken question.",
            transcript=spoken,
            gold_numbers=[float(a + b)],
        ))
    return rows


def generate(seed: int = 20261205) -> list[dict]:
    countries = {
        "test": _COUNTRY_ORDER[:16],
        "train": _COUNTRY_ORDER[16:26],
        "cal": _COUNTRY_ORDER[26:],
    }
    books = {
        "test": _BOOK_ORDER[:6],
        "train": _BOOK_ORDER[6:14],
        "cal": _BOOK_ORDER[14:],
    }
    # Independent streams so a change to one kind does not reshuffle another.
    rows = []
    for split in ("train", "cal", "test"):
        rng = random.Random(f"{seed}-{split}")
        made = []
        made += _factual(split, countries[split], books[split])
        made += _math(split, random.Random(f"{seed}-{split}-math"))
        made += _hops(split)
        made += _tools(split, random.Random(f"{seed}-{split}-tool"))
        made += _images(split, random.Random(f"{seed}-{split}-image"))
        made += _audio(split, countries[split], random.Random(f"{seed}-{split}-audio"))
        expected = sum(COUNTS[split].values())
        if len(made) != expected:
            raise RuntimeError(f"{split} produced {len(made)} rows, expected {expected}")
        for i, row in enumerate(made):
            row["id"] = f"{split}-{row['kind']}-{i:04d}"
            row["split"] = split
        rows.extend(made)
        del rng
    if len(rows) != 1400:
        raise RuntimeError(f"expected 1400 rows, got {len(rows)}")
    return rows
