"""
Unit tests for offer_copilot's deterministic layers (1, 3, 4, 5).

Layers 2 and 6 (extract_features, build_rationale) call a model and are
deliberately not exercised here: the read-side model call is validated by
running the tool end to end (`python offer_copilot.py --provider mock`),
not by a unit test.

`data/historical_properties_aug.csv` and `data/test_properties_aug.json` are
the exercise's own fixture files and are not included in this repo -- drop
your copies in `data/` (same filenames) to run the full suite. These tests
skip cleanly if they are not present, so `pytest` stays green either way.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from offer_copilot import (
    CSV_PATH, Comp, Query, fit_local_distribution, load_comps, pick_offer,
    query_from_comp, similarity, tag_by_exact_phrase, win_prob_at,
)

requires_req_data = pytest.mark.skipif(
    not CSV_PATH.exists(), reason="Req/ exercise data not present on this machine")


def make_comp(**kw) -> Comp:
    base = dict(listing_id="X-1", area="Austin TX", neighborhood="Mueller",
                description="", list_price=500000.0, property_type="sfh",
                beds=3, baths=2.0, sqft=1800, year_built=2010, hoa_monthly=0.0,
                tags=set(), num_offers=3, winning_offer=510000.0, our_offer=505000.0,
                won=True, days_on_market=10)
    base.update(kw)
    return Comp(**base)


# ---------------------------------------------------------------- layer 1: tagging
def test_exact_phrase_does_not_collide_on_substrings():
    # "needs new roof and hvac" contains "new roof and hvac" as a literal
    # substring -- a substring-based tagger would wrongly fire both tags off
    # one segment. Exact-segment matching must not.
    tags = tag_by_exact_phrase("Needs new roof and hvac. Fresh paint throughout.")
    assert tags == {"needs_moderate_work", "recently_renovated"}


def test_exact_phrase_ignores_unmapped_segments():
    assert tag_by_exact_phrase("HOA $225/mo.") == set()


@requires_req_data
def test_every_historical_row_parses_with_no_leftover_tail_segments():
    from offer_copilot import DESC_PATTERN, EXACT_PHRASE_MAP
    comps = load_comps()
    assert len(comps) > 0
    for c in comps:
        assert c.beds is not None and c.sqft is not None and c.year_built is not None
    # No tail segment silently falls through the vocabulary except HOA notes.
    leftover = set()
    for c in comps:
        m = DESC_PATTERN.match(c.description)
        for seg in m.group(7).split(". "):
            key = seg.strip().rstrip(".").lower()
            if key and key not in EXACT_PHRASE_MAP and "hoa" not in key:
                leftover.add(key)
    assert not leftover


@requires_req_data
def test_won_is_exactly_our_offer_at_or_above_winning_offer():
    """The empirical fact the win-probability model is built on. If this ever
    stops holding (e.g. the exercise data is regenerated), the distribution-fit
    approach needs re-justifying, so pin it with a test."""
    comps = load_comps()
    assert all((c.our_offer >= c.winning_offer) == c.won for c in comps)


# ---------------------------------------------------------------- layer 3: retrieval
def test_similarity_rewards_matching_metro_type_and_size():
    q = Query(area="Austin TX", property_type="sfh", beds=3, baths=2.0,
              sqft=1800, year_built=2010, tags=set())
    close = make_comp(area="Austin TX", property_type="sfh", beds=3, baths=2.0,
                      sqft=1850, year_built=2012)
    far = make_comp(area="Boise ID", property_type="condo", beds=1, baths=1.0,
                    sqft=700, year_built=1960, list_price=250000.0)
    assert similarity(q, 500000.0, close) > similarity(q, 500000.0, far)


def test_similarity_rewards_tag_overlap():
    q = Query(area="Austin TX", property_type="sfh", beds=3, baths=2.0,
              sqft=1800, year_built=2010, tags={"top_school_district", "chef_kitchen"})
    overlapping = make_comp(tags={"top_school_district", "chef_kitchen"})
    disjoint = make_comp(tags={"needs_major_work", "cash_preferred"})
    assert similarity(q, 500000.0, overlapping) > similarity(q, 500000.0, disjoint)


# ---------------------------------------------------------------- layer 4: win-prob model
def test_thin_comp_set_shrinks_toward_the_prior():
    prior_mu, prior_sigma = 1.00, 0.05
    # A single comp far from the prior should barely move the estimate.
    mu, sigma = fit_local_distribution(xs=[1.20], weights=[0.3],
                                       prior_mu=prior_mu, prior_sigma=prior_sigma)
    assert abs(mu - prior_mu) < abs(1.20 - prior_mu)
    assert sigma >= prior_sigma * 0.5   # stays wide, does not collapse to near-zero


def test_many_agreeing_comps_pull_the_estimate_toward_them():
    prior_mu, prior_sigma = 1.00, 0.05
    xs = [1.10] * 20
    ws = [1.0] * 20
    mu, sigma = fit_local_distribution(xs, ws, prior_mu, prior_sigma)
    assert abs(mu - 1.10) < abs(mu - prior_mu)


def test_win_prob_increases_with_offer_ratio():
    mu, sigma = 1.00, 0.04
    lo = win_prob_at(mu, sigma, 0.95)
    mid = win_prob_at(mu, sigma, 1.00)
    hi = win_prob_at(mu, sigma, 1.08)
    assert lo < mid < hi


# ---------------------------------------------------------------- layer 5: offer selection
def test_pick_offer_round_trips_the_target_win_probability():
    mu, sigma = 1.00, 0.04
    list_price = 500000.0
    for target in (0.5, 0.65, 0.8):
        offer, win_prob = pick_offer(mu, sigma, list_price, target)
        # $500 rounding means we can only match the target approximately
        assert abs(win_prob - target) < 0.03


def test_pick_offer_is_monotonic_in_target():
    mu, sigma = 1.00, 0.04
    o_low, _ = pick_offer(mu, sigma, 500000.0, 0.4)
    o_high, _ = pick_offer(mu, sigma, 500000.0, 0.9)
    assert o_high > o_low
