# Offer Copilot

A `recommend_offer(listing_text, list_price) -> dict` for a buyer's-agent brokerage:
given a free-text listing and its list price, recommend a dollar offer, an
estimated probability of winning at that offer, and a rationale grounded in
comparable historical sales.

```
raw listing text ─▶ 1 tag corpus ─▶ 2 extract  ─▶ 3 retrieve  ─▶ 4 fit win-curve ─▶ 5 pick offer ─▶ 6 rationale
                      (code)          (LLM)          (code)         (code)            (code)          (LLM)
```

The model does exactly two things: read messy prose into a fixed schema, and
turn already-computed numbers into a sentence a human can read. It never
outputs the dollar amount and never computes the win probability -- every
number in the returned dict traces back to the historical CSV through
arithmetic you can step through.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # fill in COHERE_API_KEY (or GROQ_API_KEY)
```

`data/` includes the exercise's fixture files (`historical_properties_aug.csv`,
`test_properties_aug.json`) as provided.

## Run it

```bash
python offer_copilot.py                    # the 5 provided test cases
python offer_copilot.py --provider mock     # no API key needed, exercises the whole pipeline
python offer_copilot.py --backtest          # leave-one-out calibration report, zero LLM calls
python offer_copilot.py --target 0.8        # bid to win 80% of the time instead of the 65% default
python -m pytest                            # unit tests for the deterministic layers
```

## How it works

**1. Tag the historical corpus (deterministic).** The provided listing
descriptions are built from a small set of template phrases. `tag_by_exact_phrase`
matches each description segment against that fixed vocabulary exactly (not by
substring, since some phrases are substrings of others -- see the comment on
that function). This tags all 1000 historical rows for free, with zero model
calls.

**2. Extract features from the live listing (the only read-side model call).**
`extract_features` maps free-form listing prose onto the same fixed vocabulary
via a pydantic schema. Note what is *not* in that schema: no offer, no price
target, no win probability. The model cannot output the number this tool
exists to produce.

**3. Retrieve comparable sales (deterministic).** A kernel similarity score
over metro, property type, size, price, and tag overlap. Competition level
(`num_offers`) is deliberately *not* a similarity dimension -- it's the kind of
thing that varies with how many offers a listing draws, which is what's being
estimated, so matching on it would leak the outcome into the query.

**4. Fit a local win-probability model (deterministic).** The first version of
this fit `won ~ f(offer_ratio)` directly with a weighted logistic regression.
A leave-one-out backtest showed it performing *worse* than a constant baseline.
The reason: in this data, `won` turns out to be an exact deterministic
threshold -- `our_offer >= winning_offer` -- not a noisy outcome per offer.
Fitting a binary classifier on a deterministic threshold throws away most of
the signal, because it collapses each comp's informative
`winning_offer / list_price` ratio down to one bit.

The model instead fits the *distribution* of that ratio among similar comps
(weighted mean/std, shrunk toward the corpus-wide prior by effective sample
size when the local neighbourhood is thin), and reads the win probability for
a candidate offer off that distribution's CDF. Re-running the same
leave-one-out backtest after the change improved the Brier score from worse
than the constant-baseline reference down to meaningfully better than it,
with the calibration buckets trending monotonically instead of inverted.
`python offer_copilot.py --backtest` reproduces this and is also the answer to
"how would you monitor calibration over time" -- it runs with zero LLM calls,
so it's cheap enough to run on every prompt/model change or on a rolling
window in production to catch drift.

**5. Pick the offer (deterministic).** Bisection search on the fitted CDF for
the ratio that hits the target win probability, clipped to a sane band and
rounded to a real-world increment.

A second, independent guardrail also runs here: even a comp pool that scores
well on metro/type/size is not a real precedent if the candidate's price sits
far outside what those comps actually sold for. This caught a real bug during
testing -- a listing described as "45 minutes from Columbus" got its metro
extracted as "Columbus" by the model, matching it against $220k+ urban comps
for a $128k listing. The fix was two-layered: a prompt clarification (a
reference city is not the same as the property's actual location), plus a
hard price-range check that doesn't depend on the extraction being right.

**6. Rationale (the second model call).** Handed the already-computed offer,
win probability, and the specific comps retrieved -- it explains, it doesn't
decide. Any comp id it cites that wasn't actually retrieved voids the whole
rationale, falling back to a deterministic template built from the same
facts.

## Handling weak or missing precedent

Two of the provided test cases are deliberately out-of-distribution: a
commercial mixed-use property (no comps of that type exist at all) and a
rural listing well below anything in the price range. Both correctly set
`needs_human_review: True` with a specific reason rather than reporting a
falsely confident number -- the first because no historical precedent exists
for that property type, the second via the price-range guardrail above.

## Design choices worth calling out

- **One-parameter local fit.** With ~20 weighted comps, fitting more than the
  offer-ratio distribution itself would overfit noise. The extra context
  (condition, deal signals, competition-adjacent tags) already did its job in
  retrieval by choosing which comps count as neighbors.
- **No ML dependency.** The win-probability model is a hand-rolled weighted
  mean/variance and a bisection search over the normal CDF (`math.erf`) --
  about 40 lines, easy to verify line by line, and one less dependency to
  explain.
- **Deterministic tagging on the historical side.** The 1000 historical
  descriptions are template-generated; tagging them with an LLM would cost
  1000 calls for zero benefit. The model is reserved for the one thing it's
  actually needed for: reading the live listing's free-form prose.
