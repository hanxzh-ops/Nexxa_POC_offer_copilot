"""
Worked reference: unstructured listing text -> a defensible offer recommendation
for a buyer's-agent brokerage.

    raw listing text ─▶ 1 tag corpus ─▶ 2 extract  ─▶ 3 retrieve  ─▶ 4 fit win-curve ─▶ 5 pick offer ─▶ 6 rationale
                          (code)          (LLM)          (code)         (code)            (code)          (LLM)

Same split as the rest of this repo: the model only does two things -- read
messy prose into a fixed schema, and turn already-computed numbers into a
sentence a human can read. It never outputs the dollar amount and it never
computes the win probability. Every number in the returned dict traces back
to `data/historical_properties_aug.csv` through arithmetic you can step through.

Run it:
    python offer_copilot.py                    # the 5 handout test cases
    python offer_copilot.py --provider mock     # no API key needed
    python offer_copilot.py --backtest          # leave-one-out calibration, no LLM calls
    python offer_copilot.py --target 0.8        # bid to win 80% of the time instead of 65%
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

import llm
from guardrails import check_citation
from llm import call_json

console = Console()

DATA_DIR = Path(__file__).parent / "data"
CSV_PATH = DATA_DIR / "historical_properties_aug.csv"
TEST_CASES_PATH = DATA_DIR / "test_properties_aug.json"

TOP_K = 20                  # comps considered for the local fit
WEAK_WEIGHT_FLOOR = 6.0     # total similarity weight below this -> retrieval is weak
WEAK_BEST_FLOOR = 3.5       # best single comp below this -> no real precedent at all
DEFAULT_TARGET_WIN_PROB = 0.65


# ==========================================================================
# Fixed vocabulary. Mined once from the historical corpus (see notes below):
# every listing description is built from ~60 template phrases. Historical
# rows get tagged by EXACT phrase match -- free, exact, zero LLM calls across
# 1000 rows. A live listing's prose won't match these phrases verbatim, so
# THAT side goes through the LLM (extract_features), mapped onto the same
# closed vocabulary. Comps and queries end up tagged in the same space even
# though they were tagged by two different mechanisms.
# ==========================================================================
ConditionTag = Literal[
    "turnkey_move_in", "recently_renovated", "dated_original",
    "needs_moderate_work", "needs_major_work", "known_structural_defect",
]
DealTag = Literal[
    "as_is_sale", "cash_preferred", "estate_or_investor_sale",
    "motivated_seller_quick_close", "upside_potential_marketing", "historic_restriction",
]
PremiumTag = Literal[
    "top_school_district", "chef_kitchen", "spa_primary_bath", "smart_home",
    "designer_finishes", "primary_suite_walk_in", "hardwood_floors",
    "open_floor_plan", "landscaped_yard", "quiet_street", "walkable_amenities",
    "energy_efficient",
]

EXACT_PHRASE_MAP: dict[str, str] = {
    # condition
    "move-in ready": "turnkey_move_in",
    "pride of ownership throughout": "turnkey_move_in",
    "renovated 2022": "recently_renovated",
    "updated kitchen 2019": "recently_renovated",
    "primary bath updated 2020": "recently_renovated",
    "new roof and hvac": "recently_renovated",
    "newer hvac system": "recently_renovated",
    "newer windows and roof": "recently_renovated",
    "updated electrical panel": "recently_renovated",
    "refinished hardwoods": "recently_renovated",
    "fresh paint throughout": "recently_renovated",
    "original kitchen, well-maintained": "dated_original",
    "original details preserved": "dated_original",
    "original hardwoods under carpet": "dated_original",
    "period fixtures intact": "dated_original",
    "vintage charm with potential": "dated_original",
    "needs cosmetic updates": "needs_moderate_work",
    "needs kitchen and bath refresh": "needs_moderate_work",
    "needs new roof and hvac": "needs_moderate_work",
    "solid bones, ready for new owner's vision": "needs_moderate_work",
    "bones are good, needs cosmetic and systems work": "needs_moderate_work",
    "needs full renovation": "needs_major_work",
    "needs everything": "needs_major_work",
    "major systems past useful life": "needs_major_work",
    "knob-and-tube wiring": "needs_major_work",
    "galvanized plumbing": "needs_major_work",
    "known foundation issues per disclosure": "known_structural_defect",
    # deal / seller signals
    "as-is sale": "as_is_sale",
    "sold strictly as-is, no contingencies preferred": "as_is_sale",
    "cash preferred": "cash_preferred",
    "cash or hard money preferred": "cash_preferred",
    "estate sale": "estate_or_investor_sale",
    "investor opportunity": "estate_or_investor_sale",
    "investor or owner-occupant with vision": "estate_or_investor_sale",
    "sellers motivated, quick close possible": "motivated_seller_quick_close",
    "bring all offers": "motivated_seller_quick_close",
    "strong upside potential in appreciating neighborhood": "upside_potential_marketing",
    "good opportunity in established neighborhood": "upside_potential_marketing",
    "historic designation - renovation restrictions apply": "historic_restriction",
    "on the national register of historic places": "historic_restriction",
    "property is in local historic overlay district": "historic_restriction",
    # premium / desirability
    "top-rated school district": "top_school_district",
    "chef's kitchen with quartz counters": "chef_kitchen",
    "spa-like primary bath": "spa_primary_bath",
    "smart home features installed": "smart_home",
    "designer lighting and fixtures": "designer_finishes",
    "primary suite with walk-in closet": "primary_suite_walk_in",
    "hardwood floors throughout": "hardwood_floors",
    "open floor plan with vaulted ceilings": "open_floor_plan",
    "professionally landscaped yard": "landscaped_yard",
    "mature landscaping with privacy": "landscaped_yard",
    "quiet tree-lined street": "quiet_street",
    "walking distance to restaurants and parks": "walkable_amenities",
    "energy-efficient appliances": "energy_efficient",
    "tankless water heater": "energy_efficient",
}

DESC_PATTERN = re.compile(
    r"^(\d+) bed, ([\d.]+) bath (.+?) in (.+?)\. (\d+) sqft, built (\d{4})\.\s*(.*)$"
)
HOA_PATTERN = re.compile(r"HOA \$(\d+)/mo", re.I)


def tag_by_exact_phrase(text: str) -> set[str]:
    """Historical-corpus tagger. Exact-segment match, not substring: 'new roof
    and hvac' and 'needs new roof and hvac' are literally different phrases in
    the template set and must not both fire off one segment."""
    tags = set()
    for seg in text.split(". "):
        key = seg.strip().rstrip(".").lower()
        if key in EXACT_PHRASE_MAP:
            tags.add(EXACT_PHRASE_MAP[key])
    return tags


# ==========================================================================
# LAYER 1 -- ingest the historical corpus. Deterministic, no model calls, and
# it has to be: 1000 rows through an LLM would blow the call/rate-limit budget
# for zero benefit, since the descriptions are template-generated text.
# ==========================================================================
@dataclass
class Comp:
    listing_id: str
    area: str
    neighborhood: str
    description: str
    list_price: float
    property_type: str
    beds: int | None
    baths: float | None
    sqft: int | None
    year_built: int | None
    hoa_monthly: float
    tags: set[str]
    num_offers: int
    winning_offer: float
    our_offer: float
    won: bool
    days_on_market: int

    @property
    def win_ratio(self) -> float:
        return self.winning_offer / self.list_price

    @property
    def our_ratio(self) -> float:
        return self.our_offer / self.list_price


def load_comps(path: Path = CSV_PATH) -> list[Comp]:
    comps = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            m = DESC_PATTERN.match(row["description"])
            beds = baths = sqft = year_built = None
            tail = row["description"]
            if m:
                beds, baths = int(m.group(1)), float(m.group(2))
                sqft, year_built = int(m.group(5)), int(m.group(6))
                tail = m.group(7)
            area, _, neighborhood = row["address_area"].partition(" - ")
            hoa = HOA_PATTERN.search(row["description"])
            comps.append(Comp(
                listing_id=row["listing_id"], area=area, neighborhood=neighborhood,
                description=row["description"], list_price=float(row["list_price"]),
                property_type=row["property_type"], beds=beds, baths=baths,
                sqft=sqft, year_built=year_built,
                hoa_monthly=float(hoa.group(1)) if hoa else 0.0,
                tags=tag_by_exact_phrase(tail),
                num_offers=int(row["num_offers"]),
                winning_offer=float(row["winning_offer"]),
                our_offer=float(row["our_offer"]),
                won=row["won"] == "1",
                days_on_market=int(row["days_on_market"]),
            ))
    return comps


# ==========================================================================
# LAYER 2 -- extract. The only read-side model call. Note what is NOT in this
# schema: no offer, no price target, no win probability. The model cannot
# output the number this tool exists to produce.
# ==========================================================================
class ListingFeatures(BaseModel):
    area: str | None = Field(default=None, description="Metro, e.g. 'Austin TX'. null if not stated.")
    neighborhood: str | None = None
    property_type: Literal["sfh", "condo", "townhouse", "luxury_sfh", "other"] = Field(
        description="'other' for anything that is not a single residential unit for sale "
                     "to an owner-occupant or individual investor (e.g. commercial, multi-family).")
    beds: int | None = None
    baths: float | None = None
    sqft: int | None = None
    year_built: int | None = None
    hoa_monthly: float | None = None
    condition_tags: list[ConditionTag] = Field(default_factory=list)
    deal_tags: list[DealTag] = Field(default_factory=list)
    premium_tags: list[PremiumTag] = Field(default_factory=list)
    evidence: str = Field(description="Verbatim substring backing beds/baths/sqft/year_built. Copy exactly.")
    confidence: float = Field(ge=0, le=1, description="Certainty in property_type + the numeric facts")


EXTRACT_SYSTEM = """You parse real-estate listing prose into a fixed schema for a buyer's-agent tool.

Hard rules:
- Only extract what the text explicitly states. Unstated numeric fields are null -- never infer.
- area is the metro the property IS IN, not a nearby reference city. "45 minutes from Columbus"
  or "outside Austin" means the property is NOT in Columbus / Austin -- leave area null rather
  than naming the reference city, unless the actual metro is separately stated.
- condition_tags / deal_tags / premium_tags are CLOSED vocabularies. Map paraphrases onto the
  closest tag ONLY if the text clearly supports it (e.g. "full gut renovation completed 2021:
  new roof, electrical, plumbing, HVAC" -> recently_renovated). Do not invent tags outside the enum.
- property_type = 'other' for anything that is not a single sfh/condo/townhouse/luxury home being
  sold to one buyer -- commercial, multi-family income property, land, etc.
- evidence must be an exact substring of the listing text, copied verbatim.
- confidence reflects your certainty in property_type and the numeric facts specifically, not tags."""


def extract_features(listing_text: str) -> ListingFeatures | None:
    return call_json(f"Listing:\n{listing_text}", ListingFeatures,
                      system=EXTRACT_SYSTEM, strict=False, tag="extract_listing")


# ==========================================================================
# LAYER 3 -- retrieve comparable historical listings. Deterministic kernel
# similarity over metro / type / size / price / tag overlap. Competition
# level (num_offers) is deliberately NOT a similarity dimension: we do not
# know how many offers the live listing will draw -- that is the thing being
# estimated -- so matching on it would leak the outcome into the query.
# ==========================================================================
@dataclass
class Query:
    area: str | None
    property_type: str
    beds: int | None
    baths: float | None
    sqft: int | None
    year_built: int | None
    tags: set[str]


def query_from_features(f: ListingFeatures) -> Query:
    return Query(f.area, f.property_type, f.beds, f.baths, f.sqft, f.year_built,
                 set(f.condition_tags) | set(f.deal_tags) | set(f.premium_tags))


def query_from_comp(c: Comp) -> Query:
    return Query(c.area, c.property_type, c.beds, c.baths, c.sqft, c.year_built, c.tags)


def _gauss(x: float, scale: float) -> float:
    return math.exp(-(x / scale) ** 2)


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(len(a | b), 1)


def similarity(q: Query, list_price: float, comp: Comp) -> float:
    s = 0.0
    if q.area and comp.area.lower() == q.area.lower():
        s += 2.5
    if q.property_type == comp.property_type and q.property_type != "other":
        s += 1.5
    if list_price and comp.list_price:
        s += 2.0 * _gauss(math.log(list_price / comp.list_price), 0.35)
    if q.sqft and comp.sqft:
        s += 1.5 * _gauss(math.log(q.sqft / comp.sqft), 0.35)
    if q.beds is not None and comp.beds is not None:
        s += 0.5 * _gauss(q.beds - comp.beds, 1.0)
    if q.baths is not None and comp.baths is not None:
        s += 0.3 * _gauss(q.baths - comp.baths, 1.0)
    if q.year_built and comp.year_built:
        s += 0.4 * _gauss((q.year_built - comp.year_built) / 20, 1.0)
    s += 1.5 * _jaccard(q.tags, comp.tags)
    return s


def retrieve(q: Query, list_price: float, comps: list[Comp], exclude_id: str | None = None,
            top_k: int = TOP_K) -> list[tuple[Comp, float]]:
    scored = [(c, similarity(q, list_price, c)) for c in comps if c.listing_id != exclude_id]
    scored.sort(key=lambda t: -t[1])
    return [(c, s) for c, s in scored[:top_k] if s > 0]


# ==========================================================================
# LAYER 4 -- fit the local win-probability model.
#
# The naive framing is "fit won ~ f(our_ratio)" on each comp's own bid. That
# was the first version of this file, and it backtested WORSE than a constant
# baseline. The reason: in this data, won == (our_offer >= winning_offer)
# exactly (verified on all 1000 rows) -- "won" is a deterministic threshold
# on an unobserved market-clearing price, not a noisy coin flip per offer.
# Fitting a binary classifier on a deterministic threshold throws away most
# of the signal, because it collapses each comp's very informative
# winning_offer/list_price ratio down to one bit.
#
# The right target is the DISTRIBUTION of that ratio among similar comps:
#   win_prob(our ratio) = P(winning ratio for a comp like this one <= our ratio)
# estimated as a weighted-normal fit over comps' win_ratio, shrunk toward the
# full-corpus prior by effective sample size so a thin neighbourhood widens
# instead of reporting false certainty.
# ==========================================================================
def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


_GLOBAL_PRIOR: tuple[float, float] | None = None


def global_prior(comps: list[Comp]) -> tuple[float, float]:
    """Unconditional mean/std of win_ratio across the whole corpus -- the
    prior a totally novel listing (no metro/type precedent) falls back to."""
    global _GLOBAL_PRIOR
    if _GLOBAL_PRIOR is None:
        ratios = [c.win_ratio for c in comps]
        mu = sum(ratios) / len(ratios)
        sigma = math.sqrt(sum((r - mu) ** 2 for r in ratios) / len(ratios))
        _GLOBAL_PRIOR = (mu, sigma)
    return _GLOBAL_PRIOR


def fit_local_distribution(xs: list[float], weights: list[float],
                           prior_mu: float, prior_sigma: float,
                           prior_strength: float = 5.0, min_sigma: float = 0.015) -> tuple[float, float]:
    """
    Weighted mean/std of comps' win_ratio, Empirical-Bayes shrunk toward the
    global prior by effective sample size: eff_n = (sum w)^2 / sum(w^2), the
    usual weighted-count correction (20 equally-weighted comps -> eff_n=20;
    20 comps where one dominates the weight -> eff_n close to 1). prior_strength
    is how many "comps worth" of the prior to blend in -- 5 means a
    neighbourhood needs on the order of 5 effective comps before it mostly
    overrides the corpus-wide baseline.
    """
    total_w = sum(weights)
    if total_w <= 1e-9:
        return prior_mu, prior_sigma
    mu_local = sum(w * x for w, x in zip(weights, xs)) / total_w
    var_local = sum(w * (x - mu_local) ** 2 for w, x in zip(weights, xs)) / total_w
    sw2 = sum(w * w for w in weights)
    eff_n = (total_w ** 2) / sw2 if sw2 > 1e-9 else 0.0

    shrink = eff_n / (eff_n + prior_strength)
    mu = shrink * mu_local + (1 - shrink) * prior_mu
    sigma = shrink * math.sqrt(var_local) + (1 - shrink) * prior_sigma
    return mu, max(sigma, min_sigma)


def win_prob_at(mu: float, sigma: float, ratio: float) -> float:
    """P(this offer clears the market) = P(the winning ratio for a comp like
    this one is <= our ratio), read off the fitted local distribution."""
    return norm_cdf((ratio - mu) / sigma)


# ==========================================================================
# LAYER 5 -- pick the offer. Deterministic: bisect the fitted CDF for the
# ratio that hits the target win probability, clip to a sane band, round to
# a real-world increment. (A closed-form inverse-normal exists, but a 15-line
# bisection on a monotonic function is easier to verify correct than a
# rational approximation formula copied from a reference table.)
# ==========================================================================
def pick_offer(mu: float, sigma: float, list_price: float, target: float,
               lo: float = 0.80, hi: float = 1.35) -> tuple[float, float]:
    lo_r, hi_r = lo, hi
    for _ in range(60):
        mid = (lo_r + hi_r) / 2
        if win_prob_at(mu, sigma, mid) < target:
            lo_r = mid
        else:
            hi_r = mid
    ratio = (lo_r + hi_r) / 2
    offer = round(ratio * list_price / 500) * 500
    return float(offer), win_prob_at(mu, sigma, offer / list_price)


# ==========================================================================
# LAYER 6 -- rationale. The only other model call. It is handed the numbers
# already computed in layer 5 and the comps already retrieved in layer 3 --
# it explains, it does not decide. Any comp id it did not actually receive
# voids the whole rationale (same pattern as compliance.py's clause check).
# ==========================================================================
class Rationale(BaseModel):
    text: str = Field(description="2-4 sentences an agent could paste into a client email")
    cited_comp_ids: list[str] = Field(default_factory=list,
        description="listing_ids from the comps you were given that you referenced in text")


RATIONALE_SYSTEM = """You explain an already-computed offer recommendation to a real-estate agent's
client. You do not choose the number -- it is given to you. Write 2-4 plain-English sentences.
Reference at least one specific comp by its listing_id. Never invent a comp id, a price, or a
percentage that was not given to you. If the comp set is thin, say so plainly instead of sounding
confident."""


def build_rationale(features: ListingFeatures, offer: float, win_prob: float, list_price: float,
                    comps: list[tuple[Comp, float]], weak: bool) -> tuple[str, bool]:
    """Returns (text, was_llm_grounded). Falls back to a deterministic template if the
    LLM cites a comp we never retrieved -- never ships an ungrounded sentence."""
    allowed_ids = {c.listing_id for c, _ in comps}
    comp_lines = "\n".join(
        f"- {c.listing_id}: {c.area} {c.neighborhood}, list ${c.list_price:,.0f}, "
        f"winning offer was {c.win_ratio*100:.1f}% of list, {'WON' if c.won else 'lost'}"
        for c, _ in comps[:6]
    )
    prompt = (
        f"Recommended offer: ${offer:,.0f} on a ${list_price:,.0f} list "
        f"({offer/list_price*100:.1f}% of list).\n"
        f"Estimated win probability at that offer: {win_prob*100:.0f}%.\n"
        f"Comp confidence: {'LOW -- few close historical comps' if weak else 'normal'}.\n"
        f"Comparable historical sales used:\n{comp_lines or '(none found)'}"
    )
    r = call_json(prompt, Rationale, system=RATIONALE_SYSTEM, strict=False, tag="rationale")
    if r and all(check_citation(cid, allowed_ids).ok for cid in r.cited_comp_ids) and r.cited_comp_ids:
        return r.text, True

    ids = ", ".join(c.listing_id for c, _ in comps[:3]) or "no close historical comps"
    caveat = " Comp coverage here is thin, so treat this as a wider-than-usual estimate." if weak else ""
    return (f"Recommending ${offer:,.0f} ({offer/list_price*100:.1f}% of list), "
            f"an estimated {win_prob*100:.0f}% chance to win, based on {len(comps)} comparable "
            f"sales including {ids}.{caveat}"), False


# ==========================================================================
# Orchestration -- the function the handout asks for.
# ==========================================================================
_COMPS_CACHE: list[Comp] | None = None


def _comps() -> list[Comp]:
    global _COMPS_CACHE
    if _COMPS_CACHE is None:
        _COMPS_CACHE = load_comps()
    return _COMPS_CACHE


def recommend_offer(listing_text: str, list_price: float,
                    target_win_prob: float = DEFAULT_TARGET_WIN_PROB) -> dict:
    """
    Returns a dict with at minimum:
      - offer: float, the recommended offer amount in dollars
      - win_prob: float in [0, 1], estimated probability of winning at that offer
      - rationale: str, a short explanation the agent can show the client
    """
    comps = _comps()
    features = extract_features(listing_text)
    review_reasons = []
    if features is None:
        # Structured extraction failed outright -- do not guess at a price with
        # no read on the property at all. List price is the only safe anchor.
        return {
            "offer": list_price, "win_prob": 0.5,
            "rationale": "Could not parse this listing's text into structured features. "
                        "Defaulting to list price; needs manual review.",
            "needs_human_review": True, "review_reason": "extraction_failed",
            "n_comps": 0, "comps_used": [], "extracted_features": None,
        }

    q = query_from_features(features)
    ranked = retrieve(q, list_price, comps)
    best_score = ranked[0][1] if ranked else 0.0
    total_weight = sum(s for _, s in ranked)
    weak = total_weight < WEAK_WEIGHT_FLOOR or best_score < WEAK_BEST_FLOOR
    if weak:
        review_reasons.append("thin or no comps close in metro/type/size/price")

    # Hard backstop independent of the composite similarity score above: a
    # pool that scores well on metro/type/size is still not a real precedent
    # if this listing's price sits far outside what those comps actually sold
    # for. (Caught in testing: a rural property "45 minutes from Columbus"
    # got its area extracted as "Columbus OH" and matched urban $220k+ comps
    # against a $128k listing -- the composite score alone did not flag it.)
    if ranked:
        pool_prices = sorted(c.list_price for c, _ in ranked)
        pool_median_price = pool_prices[len(pool_prices) // 2]
        if abs(math.log(list_price / pool_median_price)) > 0.45:
            weak = True
            review_reasons.append(
                f"list price (${list_price:,.0f}) is far from retrieved comps' median "
                f"(${pool_median_price:,.0f}) -- possible area mismatch or a genuinely novel price tier")

    pool = ranked
    if not pool:
        # No signal at all (e.g. commercial, out-of-footprint metro). Widen to
        # same-property-type as a last resort; fit_local_distribution below
        # will still shrink heavily toward the corpus-wide prior.
        fallback = [c for c in comps if c.property_type == features.property_type] or comps
        pool = [(c, 0.1) for c in fallback[:TOP_K]]
        review_reasons.append(f"property_type={features.property_type!r} has no strong precedent")

    prior_mu, prior_sigma = global_prior(comps)
    xs = [c.win_ratio for c, _ in pool]
    ws = [w for _, w in pool]
    mu, sigma = fit_local_distribution(xs, ws, prior_mu, prior_sigma)

    offer, win_prob = pick_offer(mu, sigma, list_price, target_win_prob)

    if features.confidence < 0.5:
        review_reasons.append(f"low extraction confidence ({features.confidence:.2f})")

    rationale, _grounded = build_rationale(features, offer, win_prob, list_price, ranked or pool, weak)

    return {
        "offer": offer,
        "win_prob": round(win_prob, 3),
        "rationale": rationale,
        "offer_to_list_ratio": round(offer / list_price, 4),
        "target_win_prob": target_win_prob,
        "n_comps": len(pool),
        "comps_used": [c.listing_id for c, _ in pool[:8]],
        "extracted_features": features.model_dump(),
        "confidence": round(min(features.confidence, 1.0 if not weak else 0.5), 3),
        "needs_human_review": weak or features.confidence < 0.5,
        "review_reason": "; ".join(review_reasons) if review_reasons else None,
    }


# ==========================================================================
# Calibration / drift check -- leave-one-out over the historical set itself.
# Zero LLM calls: each comp already carries its own deterministic tags, so
# the query side of layer 2 is skipped entirely. This is the offline
# equivalent of eval.py -- the thing you'd run after every prompt or model
# change, and again on a rolling window in production to catch drift.
# ==========================================================================
def backtest(comps: list[Comp] | None = None, buckets: int = 10) -> dict:
    comps = comps or _comps()
    prior_mu, prior_sigma = global_prior(comps)
    preds, actuals = [], []
    for held_out in comps:
        q = query_from_comp(held_out)
        pool = retrieve(q, held_out.list_price, comps, exclude_id=held_out.listing_id)
        if not pool:
            continue
        xs = [c.win_ratio for c, _ in pool]
        ws = [w for _, w in pool]
        mu, sigma = fit_local_distribution(xs, ws, prior_mu, prior_sigma)
        # Evaluate at held_out's own bid ratio: did the model's win probability
        # for THAT ratio match whether held_out actually won?
        p = win_prob_at(mu, sigma, held_out.our_ratio)
        preds.append(p)
        actuals.append(1 if held_out.won else 0)

    n = len(preds)
    brier = sum((p - y) ** 2 for p, y in zip(preds, actuals)) / n

    rows = sorted(zip(preds, actuals))
    bucket_size = max(n // buckets, 1)
    table = []
    for i in range(0, n, bucket_size):
        chunk = rows[i:i + bucket_size]
        if not chunk:
            continue
        mean_pred = sum(p for p, _ in chunk) / len(chunk)
        mean_actual = sum(y for _, y in chunk) / len(chunk)
        table.append({"n": len(chunk), "mean_predicted": round(mean_pred, 3),
                      "actual_win_rate": round(mean_actual, 3)})
    return {"n": n, "brier_score": round(brier, 4), "calibration_buckets": table}


# ==========================================================================
def _print_result(test_id: str, scenario: str, out: dict) -> None:
    console.rule(f"[bold]{test_id}")
    console.print(f"[dim]{scenario}[/]")
    console.print(f"  offer            [bold]${out['offer']:,.0f}[/]  "
                  f"({out.get('offer_to_list_ratio', 0) * 100:.1f}% of list)")
    console.print(f"  win_prob         {out['win_prob'] * 100:.0f}%  "
                  f"(target {out.get('target_win_prob', 0) * 100:.0f}%)")
    console.print(f"  needs_review     {out.get('needs_human_review')}  "
                  f"{out.get('review_reason') or ''}")
    console.print(f"  n_comps          {out.get('n_comps')}  used: {out.get('comps_used')}")
    console.print(f"  rationale        {out['rationale']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", help="cohere | groq | gemini | openai | mock")
    ap.add_argument("--model")
    ap.add_argument("--target", type=float, default=DEFAULT_TARGET_WIN_PROB)
    ap.add_argument("--backtest", action="store_true", help="leave-one-out calibration, no LLM calls")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.provider:
        llm.use(args.provider, args.model)

    if args.backtest:
        report = backtest()
        console.rule("[bold]leave-one-out calibration")
        console.print(f"n={report['n']}  brier_score={report['brier_score']}  "
                      f"(0=perfect, 0.25=coin flip with no signal)")
        t = Table("n", "mean predicted", "actual win rate")
        for row in report["calibration_buckets"]:
            t.add_row(str(row["n"]), f"{row['mean_predicted']:.2f}", f"{row['actual_win_rate']:.2f}")
        console.print(t)
        return

    console.print(f"[dim]provider={llm.PROVIDER} model={llm.MODEL} target_win_prob={args.target}[/]")
    cases = json.loads(TEST_CASES_PATH.read_text())
    if args.limit:
        cases = cases[: args.limit]
    for case in cases:
        out = recommend_offer(case["listing_text"], case["list_price"], target_win_prob=args.target)
        _print_result(case["test_id"], case["scenario"], out)

    console.rule("[bold]llm usage")
    console.print(f"[dim]{llm.BUDGET.summary()}[/]")


if __name__ == "__main__":
    main()
