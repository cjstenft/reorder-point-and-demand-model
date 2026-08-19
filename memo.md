# Reorder Point Recommendation — SKU 85123A (White Hanging Heart T-Light Holder)

**My actual recommendation is 898 units — but that's for retail demand
only, and it requires pulling bulk/wholesale orders out of this item's
automated reorder trigger first (see "the bulk-order finding" at the
bottom for the full case and the number behind it).** Until that
operational split is set up, use **1,708 units** instead — not the 1,392 a
standard formula would suggest, because this item's sales don't fit that
formula's assumptions (see "why this number, not a lower one" just below).
Read "what I'd want confirmed" before setting either number live.

## The inputs behind this number

| Input | Value |
|---|---|
| Product | SKU 85123A — White Hanging Heart T-Light Holder |
| Supplier lead time | 7 days |
| Target service level | 95% (aim to have stock on hand in about 19 of every 20 order cycles) |
| Demand history used | last 90 days (Sept 11 – Dec 9, 2011) |
| Average daily sales | 103 units/day |
| Day-to-day swing in sales | ±155 units/day (unusually wide — this is exactly why the calculation below isn't a standard textbook formula) |
| Method used | Looked directly at real 7-day sales stretches from history, rather than assuming a bell-curve shape (see below) |
| Resulting safety cushion | 989 units, on top of about 719 units of expected sales during the 7-day wait (719 = 103/day × 7 days) |

## Why this number, not the smaller "textbook" number

The standard formula most inventory software uses assumes daily sales swing
evenly in both directions around an average — some days a bit higher, some
a bit lower, in a smooth, symmetric pattern (a bell curve). Plug this
item's numbers into that standard formula and it says reorder at **1,392
units** — noticeably lower than the number I'm actually recommending.

That formula assumes something this item's sales don't actually do. Look at
the inputs table above: the day-to-day swing (±155 units) is *bigger* than
the average sale itself (103 units). That can't happen with a normal,
evenly-balanced bell curve — it's the signature of a distribution where
most days are calm and predictable, but a handful of days are dramatically
higher. That's exactly what the bulk-order pattern described further down
produces. A formula built for a symmetric bell curve has no way to
represent "usually calm, occasionally huge," so it ends up guessing too low
for how bad a real bad week can get.

So instead of trusting that formula's assumption, I looked directly at what
actually happened: I sampled thousands of real 7-day stretches from the
last 90 days of actual sales and asked, "1 time in 20, how bad did a
stretch like this really get?" That approach doesn't need to assume any
particular shape — it just reports the real history back. Its answer:
**1,708 units** — 316 units (23%) higher than the standard formula.

**That's why I'm recommending the higher number.** The standard formula
isn't wrong because of an arithmetic mistake — it's wrong because its core
assumption (that sales swing symmetrically) doesn't match how this specific
item actually sells. One honest caveat: this direct approach is only as
good as the history it's built from, and 90 days contains a limited number
of genuinely bad stretches to learn from — see "what I'd want confirmed"
for why more history would make this number more reliable. Both numbers,
side by side, are in
[`outputs/reorder_point.csv`](outputs/reorder_point.csv), and the full
methodology for both is in `README.md`.

*(A small bookkeeping note, for anyone checking the arithmetic: the 719 in
the table above and the 719 used to size the 989-unit cushion are the same
number — expected sales during the wait, calculated the same simple way for
both methods so their cushions are directly comparable. The real 7-day
stretches I sampled from history average out to about 708 units on their
own, which is a related but different number - it's what actually happened
historically, not the "expected sales" figure the cushion is measured
against. 719 + 989 = 1,708, the number at the top of this memo; 708 doesn't
belong in that sum, and an earlier version of this memo mistakenly showed it
there.)*

## The tradeoff you actually own: what does a safer target cost?

I picked 95% as the target above (aim to have stock on hand in 19 of every
20 order cycles), but that number is a business call, not something I can
make for you — it's a direct tradeoff between how much inventory you carry
and how often you're willing to risk running out. Here's what moving that
target actually costs, in units you'd need to keep on hand:

| Target service level | Reorder point | Extra units vs. the step before |
|---|---|---|
| 90% | 1,295 units | — |
| 95% | 1,708 units | **+413 units** |
| 97% | 1,746 units | +38 units |
| 99% | 1,751 units | +5 units |

![Reorder point vs. target service level: a steep rise from 90% to 95%, then a nearly flat line through 97% and 99%](outputs/service_level_tradeoff.png)

**Almost the entire cost of choosing a safer target is paid in one step —
moving from 90% to 95% alone costs 413 extra units on the shelf.** Past
that, going even further to 97% or 99% barely moves the number: +38 units,
then +5. So if you're willing to carry the inventory for a 95% target at
all, pushing to 97% or 99% is nearly free additional protection on top of
it, at least based on the last 90 days of real sales.

One honest caveat, so this doesn't get oversold: that "almost free" pattern
above 95% is partly a symptom of only having 90 days of history to learn
from, not a guarantee that will hold forever. Asking for the 97th or 99th
percentile is essentially asking "how bad were the worst 2-3 weeks in the
last 90 days" — and there simply aren't many more weeks than that to tell
those percentiles apart. With a full year of data behind it, the true cost
of pushing past 95% might come out higher than this snapshot suggests. I
wouldn't bet on the exact "+5 units" holding up, but the broad shape — most
of the cost comes from leaving 90% in the first place, not from chasing
99% — is a reasonable read of what's actually happened recently. Full
numbers for both calculation methods, all four levels:
[`outputs/service_level_sensitivity.csv`](outputs/service_level_sensitivity.csv).

## How good is the forecast, in plain terms?

The first time I checked the model, I only tested it on one six-week
stretch — and it looked like a modest win over just guessing from recent
history. But testing a model once is a bit like judging a salesperson from
a single good (or bad) month: you don't actually know if you got a
representative result. So I went back and tested it properly: **40 separate
times**, at 40 different points spread across nearly the whole year, each
time hiding the next week of actual sales, asking the model to predict it,
and checking the answer. That's a much fairer trial, and it changed the
conclusion.

**Across those 40 tests, the model was not reliably more accurate than a
simple rule like "assume this week looks like recent weeks."** Head-to-head,
the model only beat that kind of simple guess about **1 time in 4** (11 out
of 40 tests). On a typical week, a simple guess based on recent history does
just as well, or better.

That sounds like the model isn't worth using. But there's a real, useful
exception, and it's the reason I still recommend keeping it in the loop:

**The simplest guess occasionally fails badly. The model almost never does.**

The simplest rule I tested just assumes next week will repeat whatever
happened most recently — literally copies one day's sales forward across
the whole week. Most weeks that's a fine bet. But if that one day happened
to include something unusual — like the 1,010-unit bulk order flagged
below — the simple rule doesn't just get one day wrong, it repeats that
one unusual day seven times over, and the miss can be spectacular. That's
not a one-off: across the 40 tests, the simple rule had a "bad week" (an
error more than double its own normal miss) **1 test in 5**. The
forecasting model had a bad week that badly only **1 test in 13**, and even
its worst week was a much smaller miss. The single worst example makes the
gap vivid: on one stretch, the simple rule missed by about **2,056 units in
a single week**; the forecasting model, tested on that exact same stretch,
missed by only about **70 units** — nearly 30 times closer.

So the honest way to describe what the model does is: **it isn't better at
guessing a normal week. It's insurance against a bad one.** It rarely wins
the "who guessed closer this week" contest, but it also essentially never
blows up the way the simple rule occasionally does. For a reorder trigger
that's meant to run unattended, protection against a rare, expensive miss
is a real benefit — it just isn't the benefit "better forecasting" usually
implies, and I don't want to oversell it as one.

**Bottom line: don't expect this model to consistently out-guess a simple
rule — the evidence says it won't, most weeks. Do expect it to protect you
from the rare week a simple rule gets badly wrong.** That's a narrower,
more honest claim than "this model forecasts demand well." It's also the
main reason the reorder point above is built directly from historical sales
patterns — a formula or, better, direct resampling of real history — rather
than from the model's forecast. Every number above comes from
[`outputs/rolling_backtest_detail.csv`](outputs/rolling_backtest_detail.csv)
(one row per test) and
[`outputs/rolling_backtest_summary.csv`](outputs/rolling_backtest_summary.csv);
the full methodology and the single-test result that prompted re-testing
this properly are both in `README.md`.

## What this does NOT account for

- **Seasonal spikes beyond the weekly pattern.** This model only knows
  "Mondays differ from Saturdays." It does not know about Christmas,
  Valentine's Day, or other calendar events that could spike or crater
  demand for a gift item like this one. The test window (late Oct–Dec 2011)
  does include the run-up to Christmas, so some of that is baked in by
  coincidence, but the model wasn't told what any of those dates meant.
- **Stockouts already baked into the history.** If this item was ever
  out of stock during the last 90 days, sales that day would show as low
  or zero — not because customers didn't want it, but because it wasn't
  available to buy. That would make the model *underestimate* real demand.
  I did not cross-check inventory records for this, because I don't have
  them.
- **Supplier variability.** The lead time is treated as a fixed 7 days.
  Real lead times slip — customs delays, supplier stockouts, holiday
  shipping slowdowns. This number does not build in any cushion for a late
  delivery, only for demand variability during an on-time delivery.
- **Price changes or promotions.** If this item goes on sale, or the price
  changes, demand will shift and this model won't know until after the fact.
- **Discontinuation or product changes.** The model assumes this SKU keeps
  selling the way it has been. It has no way to flag if the product is being
  phased out or replaced.

## What I'd want confirmed before trusting this for a live PO trigger

1. **Check for stockout days in the last 90 days of history.** If this item
   was unavailable on any of those days, the "average daily sales" number
   above is too low, and so is the reorder point. This is the single
   biggest risk to this number being wrong.
2. **Confirm the 7-day lead time with the actual supplier**, ideally as a
   range (best case / typical / worst case) rather than one number, since
   the current formula does not add any cushion for a late shipment.
3. **Decide if 95% service level is the right target for this item** —
   see "the tradeoff you actually own" above for the actual cost of each
   option. A cheap, high-turnover item like this one can often justify
   pushing to 99%, and on the evidence here that's nearly free once you're
   already past 95%. A more expensive or slow-moving item might not be
   worth even the 95% cushion. I picked 95% as a reasonable default, not
   because it's provably correct for this product.
4. **Re-run this after a full year of fresh data**, ideally including at
   least one more holiday cycle, so the weekly pattern and the safety stock
   number aren't leaning on a single Christmas season. This matters even
   more for the recommended number than it would for the textbook one: the
   "look directly at real history" approach only had about 90 days of real
   stretches to learn from, so its estimate of "how bad can a bad week get"
   is built from a fairly small handful of genuinely bad stretches. More
   history would make that estimate meaningfully more trustworthy in either
   direction.
5. **Get someone who owns the P&L to confirm the cost tradeoff.** This
   number is calculated purely from a sales-variability method, not from
   what a stockout actually costs you. It doesn't know what a stockout
   costs (a lost sale? an annoyed wholesale customer?) versus what carrying
   an extra 989 units of safety stock costs you (warehouse space, tied-up
   cash). If those costs are very lopsided, the safety stock number should
   move accordingly — and if carrying that much extra stock turns out to be
   expensive, revisiting the bulk-order segmentation idea below becomes a
   more attractive way to bring the number back down.

## Something worth flagging: a handful of bulk orders are driving most of the swing

The "day-to-day swing" number above (±155 units/day) is unusually large —
larger than the average sale itself. I dug into why, and it's not random
noise. It's one recurring wholesale-type customer.

One account (customer #17450) placed **9 large orders over the year for
this SKU**, ranging from 128 to 1,010 units each, totaling **about 11% of
all units sold** for this product. On the single busiest day in the test
window, that one customer alone bought over 1,200 units in an afternoon —
more than 10x a typical day's total sales.

More broadly: out of roughly 2,200 orders placed for this SKU, only **16 of
them (under 1%) were for 200+ units** — but those 16 orders account for
**27% of everything sold**. A small number of bulk buyers are quietly
setting the safety-stock math for everyone else.

(A note on where these particular numbers come from, for anyone checking my
work: unlike the reorder-point numbers above, these don't come from a
ready-made file in this project — they need the order-by-order sales detail,
which only exists in the full underlying sales log, not the smaller daily
summary file that ships with the project. `src/verify_claims.py` recomputes
them from that full log and will match every number on this page — see
`README.md` for how to get the full log.)

**Recommendation:** if it's operationally possible to separate "retail"
demand from "bulk/wholesale" demand for this SKU (e.g. a flag on large
orders, or a separate account type for known wholesale customers), it's
worth doing — and now that I've run the numbers both ways, on both methods,
it's the single change that matters most here. All four combinations:

| | All orders | Retail orders only |
|---|---|---|
| Standard formula (assumes a bell curve) | 1,392 units | 869 units |
| Real-history method (no shape assumed) | 1,708 units | **898 units** |

**The number I'd actually put in the system is 898 units — the real-history
method, applied to retail-only demand.** Two things point at that cell
specifically, not just at "lower is better":

1. **It's the only cell that fixes both problems at once.** The bell-curve
   formula's problem is assuming a shape this item's sales don't have. The
   all-orders problem is mixing in a handful of wholesale purchases that
   don't belong in a retail safety-stock calculation. 898 is the only one
   of the four numbers that avoids both mistakes simultaneously.
2. **The two methods agree with each other once bulk orders are removed —
   and that agreement is itself evidence, not a coincidence.** Look at the
   right-hand column: 869 and 898 are only 29 units (3%) apart. Now look at
   the left-hand column: 1,392 and 1,708 are 316 units (23%) apart. That
   23%-vs-3% gap is exactly what you'd expect if the bulk orders are the
   thing making this item's demand hard to model in the first place - once
   they're removed, the two very different calculation methods land almost
   on top of each other, which is a real signal that the retail-only number
   is a stable, trustworthy estimate rather than one that happens to depend
   on which method you picked.

**If the operational split isn't happening (yet), use 1,708, not 1,392.**
That's the honest fallback: keep bulk and retail demand mixed together, but
don't pretend the mix follows a bell curve. But 898 is the better number,
and the gap between 898 and 1,708 (810 units, 47%) is a real incentive to
make that operational change rather than defer it.
