# Decision usefulness: offline shadow evaluation

A decision record can be a binding choice, useful operational evidence, or routine
history. Its title, frequency, age, and type alone do not establish its usefulness
for a particular task. Preserve the original record, explicit evidence recall,
verification, standing, authority, and supersession irrespective of utility.

The existing full and abridged context formatters append a bounded "Recent
decisions" section ordered by stored weight and update time. This can repeatedly
surface unrelated operational records while a query-relevant decision is lower
in the global ordering.

## U0: a report, not a live ranking change

The pure Python callable **shadow_decision_utility** in
**kindex.decision_utility** accepts a validated **DecisionUtilityRequest**. It
does not open a graph, write state, read credentials, invoke a provider, change
query ranking, or grant authority. The caller must supply a bounded, scoped and
eligible candidate list from a single pre-outcome immutable snapshot, exact
source fingerprints, actual baseline output, existing normalized ensemble
confidence, and chronological, attributed utility judgments.

One case compares:

1. The actual baseline, preserving its ordering and underfill.
2. Relevance only, with no unrelated filler.
3. The same relevance candidate set adjusted by an evidence-supported,
   bounded utility multiplier. Unknown utility is neutral.

Only explicit human judgments enter U0 estimates; trace annotations are
reported as ignored. Evidence must match the graph, context, node, and source
version. Training and held-out episode/time boundaries are enforced. Source
fingerprints are the existing recall-cue source fingerprints, not a separate
authority token.

Reports distinguish unobserved and ambiguous outcomes from negative judgments,
show protected-evidence recall even when those IDs fall outside the candidate
window, and identify candidate coverage. A caller-attested known eligible total
must be at least the distinct union of candidate, baseline and protected IDs;
otherwise the case contradicts its own observed coverage. If external IDs or
denied aliases cannot be counted in the eligible population, leave the total
unknown rather than infer completeness. Useful recall is restricted to
unambiguous judged-useful IDs in the supplied window; it is not corpus recall.
The canonical request digest identifies the exact normalized request and is
neither a signature nor proof of input authenticity.

A later acquisition adapter must preserve the pre-outcome snapshot, identical
scope and eligibility across arms, and actual formatter cap. A held-out
evaluation should independently adjudicate candidate coverage, report refused
cases as well as successful ones, and compare relevance-only to the utility arm
before attributing improvement to the learning signal. Existing observed and
counterfactual reinforcement is a distinct learned retrieval channel; it must
not be conflated with human-evaluated utility or duplicated.

No activation, threshold rollout, schema migration, record deletion or
reclassification is implemented by U0.
