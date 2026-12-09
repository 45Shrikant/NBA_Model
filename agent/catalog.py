"""Package catalogue + matching against the session state."""
from __future__ import annotations

from dataclasses import dataclass

import yaml

from src.common import ROOT
from src.slots import MONTHS, dest_index

CATALOG_PATH = ROOT / "resources" / "packages.yaml"
EMPTY = (None, "", "UNKNOWN", "NONE")
FEST_MONTH = {"Diwali": "November", "Christmas": "December", "New Year": "December", "Holi": "March",
              "Dussehra": "October", "Summer vacation": "May", "Winter break": "December", "Eid": "April",
              "Independence Day weekend": "August"}


def load_catalog(path=CATALOG_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def travel_month(dates) -> str | None:
    if dates in EMPTY or not isinstance(dates, str):
        return None
    if dates in FEST_MONTH:
        return FEST_MONTH[dates]
    first = dates.split(" ", 1)[0]
    return first if first in MONTHS else None


@dataclass
class Match:
    package: dict
    score: float
    reasons: list[str]


def score(pkg: dict, slots: dict) -> Match:
    s, why = 0.0, []
    dest = slots.get("destination")
    if dest not in EMPTY:
        if isinstance(dest, str) and dest.startswith("STYLE:"):
            if pkg["style"] == dest.split(":", 1)[1]:
                s += 4
                why.append(f"{pkg['style'].lower()} destination")
        elif pkg["destination"] == dest:
            s += 10
            why.append(f"in {dest}")
        else:
            d = dest_index().get(dest)
            if d and d["style"] == pkg["style"]:
                s += 3
                why.append(f"similar {pkg['style'].lower()} feel to {dest}")
            else:
                s -= 4
    budget = slots.get("budget")
    if isinstance(budget, (int, float)):
        if pkg["price_pp"] <= budget:
            s += 4
            why.append("within budget")
        else:
            s -= 6 * (pkg["price_pp"] - budget) / budget
    dur = slots.get("duration")
    if isinstance(dur, (int, float)):
        gap = abs(pkg["nights"] + 1 - dur)
        s += 2 - gap
        if gap <= 1:
            why.append(f"{pkg['nights'] + 1} days fits your plan")
    month = travel_month(slots.get("travel_dates"))
    if month:
        if not pkg["best_months"] or month in pkg["best_months"]:
            s += 1.5
            why.append(f"good in {month}")
        else:
            s -= 2
    acts = slots.get("preferred_activities")
    if acts not in EMPTY:
        wanted = set(str(acts).split("; "))
        hit = wanted & set(pkg["activities"])
        s += 2 * len(hit)
        if hit:
            why.append("includes " + ", ".join(sorted(hit)))
    acc = slots.get("accommodation_preference")
    if acc not in EMPTY and pkg["stay"] == acc:
        s += 2
        why.append(f"{acc.replace('_', ' ').lower()} stay")
    tt = slots.get("travel_type")
    if tt not in EMPTY and tt in pkg.get("tags", []):
        s += 1
        why.append(f"popular with {tt.lower()} travellers")
    return Match(pkg, round(s, 2), why)


class Catalog:
    def __init__(self, packages: list[dict] | None = None):
        self.packages = packages if packages is not None else load_catalog()
        self.by_id = {p["id"]: p for p in self.packages}

    def best(self, slots: dict, exclude=(), cheaper_than: int | None = None) -> Match | None:
        pool = [p for p in self.packages if p["id"] not in exclude
                and (cheaper_than is None or p["price_pp"] < cheaper_than)]
        if not pool and cheaper_than is not None:  # nothing cheaper left: any unseen package
            pool = [p for p in self.packages if p["id"] not in exclude]
        if not pool:
            return None
        ranked = sorted((score(p, slots) for p in pool), key=lambda m: (-m.score, m.package["price_pp"]))
        return ranked[0]
