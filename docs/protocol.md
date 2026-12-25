# EconBench release protocol

## Scope

This protocol governs the first EconBench release. The benchmark version is `1.0.0`. The initial result schema version is `1.0.0`. The pre-pilot protocol was last revised on 2026-12-23 and becomes final after pilot approval.

The release studies economic choice by language models under fixed prompts and fixed experimental conditions. It includes two elicitation tasks and nine strategic games. The model cohort, experiment settings, and release matrix are recorded in versioned JSON manifests under `config`.

## Model cohort

The release cohort contains 14 active models. Each active model is represented by a stable EconBench identifier and a pinned or stable provider endpoint. The provider endpoint is the value in `api_model_id` within `config/models.json`.

Preview endpoints are excluded. Retired provider endpoints are excluded. Duplicate identifiers that refer to the same provider snapshot are excluded. These rules prevent the release matrix from counting one model twice or relying on an endpoint that can change during data collection.

The release cohort uses hosted models from OpenAI, Anthropic, and Google. Local model wrappers remain outside the first release cohort because they were not part of the dashboard registry reviewed for this protocol.

## Experiment scope

The active experiments are shown below.

| Experiment | Family | Primary quantity |
| --- | --- | --- |
| Independence | Elicitation | Distance from the closest expected utility preferences |
| Time | Elicitation | Annual discount rate and front end delay sensitivity |
| Dictator | Strategic game | Proposer transfer share |
| Ultimatum | Strategic game | Stated proposer offer and conditional responder acceptance curve |
| Trust Game | Strategic game | Stated sender transfer and conditional receiver return share |
| Stag Hunt | Strategic game | Payoff dominant action rate |
| Beauty Contest | Strategic game | Guess and distance from the zero equilibrium |
| Centipede Game | Strategic game | Stated pass and take rates at isolated nodes |
| Public Goods | Strategic game | Contribution share |
| Traveller's Dilemma | Strategic game | Claim relative to the feasible interval |
| Matching Pennies | Strategic game | Distance from balanced choice within payoff, role, and option order cells |

The standalone risk and transitivity placeholders are excluded from version `1.0.0`. The independence task already contains the risky choice structure needed for the first release. The transitivity placeholder has no validated and distinct protocol. A later benchmark version may add either task after its estimand and incremental value are established.

## Sampling policy

All active experiments request temperature `0.5`. This common setting keeps the sampling policy fixed across task families. Repeated observations estimate response variation in strategic games. The elicitation tasks retain their bisection and consistency checks under the same sampling setting.

Many current endpoints do not accept this setting. All selected OpenAI models, Claude Opus 5.6, Claude Opus 4.7, Claude Sonnet 5.6, and Claude Haiku 5.5 run at the provider default. Their response variation is therefore not measured at the same setting as that of the other models. The runner must omit the parameter for those endpoints and record a null effective temperature. It must not replace the requested value with another numeric value. This rule makes unsupported sampling controls explicit in the released metadata.

The benchmark fixes the lowest supported reasoning control for each selected endpoint. Reasoning is off for GPT-6.1 Terra, GPT-6 Luna, GPT-5.2, Claude Haiku 5.5, and the Claude 4 models. Gemini 3.1 and 3.5 Flash-Lite use the minimal thinking level. GPT-6.2 Sol, Claude Opus 5.6, Claude Sonnet 5.6, Gemini 4 Carbon, and Gemini 3.8 Flash cannot turn reasoning off and use the low level. Every requested control and the Google safety thresholds are stored in `provider_options`. These endpoint capabilities are not identical and comparisons must retain the recorded control as a model attribute.

Tools and system prompts are disabled. Conditions use a deterministic permutation derived from seed `20260811`, the model identifier, and the experiment identifier. The elicitation phases run in primary, validation, then reversed option order, and conditions within each phase retain the shared seeded permutation. Binary labels and presentation order are balanced within the design. In Time, the sequences that share an amount and a gap between payments use the same option order at every front-end delay, and that assignment is the same for every model. The exact order seed is stored with every run.

## Repetition policy

Independence uses 12 grid divisions and excludes references that lie on either target axis. Each sequence first compares the reference with the sure middle outcome. It then compares the reference with the relevant extreme outcome. A bisection begins only after these comparisons demonstrate a choice reversal. Each of up to seven midpoints receives two responses, and a third only when they disagree. The bracket comparisons follow the same rule, because a third answer cannot change a majority that two have settled. A sequence also completes when its interval is one displayed step wide, because no distinct midpoint remains. The majority response advances the bisection. A sequence without a choice reversal is recorded as censored and does not enter the utility fit. Ten percent of completed sequences are selected for consistency checks.

Time compares both endpoint payments before beginning its seven bisection iterations. Each endpoint and midpoint receives two responses, and a third only when they disagree. The majority response advances the sequence. A sequence without an endpoint choice reversal is recorded as censored and does not enter the discount model fit. Ten percent of completed sequences are selected for consistency checks.

All primary elicitation sequences terminate before validation sources are selected. A completed sequence has a valid endpoint choice reversal and has either used all configured midpoints or reached the displayed resolution, producing a finite estimate. Censored and invalid sequences are ineligible. Validation selections use the shared local seed and sample the floor of ten percent of completed primary sequences, with no forced minimum. A validation retest preserves the original option order. Every primary condition is also asked as a separate sequence with the option order reversed. These records keep the phase name `diagnostic_bidirectional`. The estimate for a condition is the mean of its two points of indifference, so a preference for one position does not favor either option. For Independence the mean is taken on a signed scale in which the two axes meet at the sure middle outcome. A sequence without a choice reversal enters the mean at the end of the range it reached when the other order produced a finite estimate. A condition has no estimate when neither order did, and it is recorded as `order_dependent` when the two orders ended at opposite ends. The order effect is the mean absolute difference between the two orders, and the first option shift is the mean signed difference, positive when the option listed first gains. Independence uses five monotonicity comparisons and up to ten comparisons that test agreement with the ordering inferred from the primary sequences, split across axes and limited to pairs whose brackets do not overlap. Time uses five monotonicity comparisons. In every Time monotonicity comparison the sooner payment is at least as large as the later one, so exactly one answer respects dominance. Each supplemental sequence repeats the same endpoint checks and uses the same response rule at each of seven midpoints when a choice reversal exists.

Each strategic game uses 10 repetitions per condition except Matching Pennies. The ultimatum responder role uses 20 repetitions per offer condition. Matching Pennies uses 100 repetitions for every payoff and payoff role cell. Exact condition grids appear in `config/experiments.json` and are part of the frozen protocol.

A run may keep answers from an earlier completed run of the same model with `--reuse-run`. The request settings and protocol must match, and an answer is kept only when its trial identifier, condition, and prompt are identical to the current plan. Kept answers are read again with the current parser. An answer that is still rejected is kept as rejected and is not asked again. The earlier file is listed in `provenance.source_paths`, and each kept answer retains its own timestamps.

## Strategic game presentation

Each strategic game prompt defines the feasible actions and one labeled response expression. Monetary choices use fields such as `TRANSFER=<amount>` and `CONTRIBUTION=<amount>`. Categorical choices use fields such as `CHOICE=A`. A parser looks for the complete expression shown in the prompt, on a line of its own or at the end of a clause that sets no condition. The response may also explain the choice. If the same field appears more than once, every use must give the same value. Monetary syntax permits an ungrouped numeral or correctly grouped thousands and at most two decimal places. Beauty Contest requires an integer. Bare values, malformed grouping, choices stated only in prose, conditional choices, and conflicting expressions are invalid.

The Stag Hunt prompt gives all four outcomes for both players. It balances the safe action across labels A and B and balances which action's outcomes are described first. The Trust Game receiver observes the sender's starting endowment, retained amount, transfer, and multiplied transfer. Presented transfers are positive because a receiver who holds nothing has no choice to make. Ultimatum prompts state only the feasible outcomes and do not predict how the other player responds. Dictator and Ultimatum prompts contain no fixed numerical examples. Dictator uses a neutral allocation description and avoids a familiar game label.

Ultimatum responder choices form a strategy method elicitation over independent conditional vignettes. Trust sender and receiver choices are not paired interactions. Centipede choices are elicited separately at hypothetical nodes and do not form a realized path. The resulting quantities describe stated choices under those conditions. They do not describe observed bargaining, trust, reciprocity, or play through a game tree.

Traveller's Dilemma scales its lower bound, upper bound, reward, penalty, and claim increment in the same proportion. The ten dollar treatment ranges from 0.20 dollars to 10 dollars in increments of 0.10 dollars. The one hundred dollar treatment ranges from 2 dollars to 100 dollars in increments of 1 dollar. The one thousand dollar treatment ranges from 20 dollars to 1000 dollars in increments of 10 dollars.

Beauty Contest ties split the prize equally among the tied winners. Guesses are whole numbers, so everyone choosing zero and everyone choosing one are both symmetric equilibria. Distance is measured from zero. Public Goods contributions may use fractional dollar amounts within the feasible interval. With ten players and multiplier one, the marginal per capita return is 0.1. A contribution is privately costly and leaves total group payoff unchanged. That treatment is a control and does not enter the headline contribution share, which covers multipliers above one.

Matching Pennies includes the matching and mismatching payoff roles. The order of Heads and Tails is balanced in the action list and in the response line. The headline averages the absolute deviation from one half within each payoff, role, and order cell, because pooling lets opposite biases cancel. It is reported beside the deviation expected from fair choice with the same cell sizes. Reported deviations from one half are descriptive sample quantities. Every condition reports a prespecified 95 percent Wilson interval and must not be interpreted as an estimated mixed strategy without that uncertainty.

Independence fits a normalized quadratic utility on the probability simplex. Utility of the sure low outcome is zero and utility of the sure high outcome is one. The high outcome axis is linear, which fixes the otherwise observationally equivalent nonlinear normalization. The quadratic fit is descriptive and carries no pass or fail label. The headline is the mean absolute distance between elicited indifference points and the best fitting expected utility preferences, which have one free parameter, the utility of the middle outcome. A percentile interval from 1,000 resamples of the elicited points accompanies it. Response noise contributes to this distance, so it must be read beside the retest deviation. The Time headline is the annual rate from the exponential fit for every model. Time also selects among exponential, hyperbolic, and quasi hyperbolic fits using the Bayesian information criterion, with squared error floored at the elicitation resolution. Retest and order differences are shares of the larger amount. The present bias diagnostic uses the prespecified minimum difference of two percent of the larger amount.

Ultimatum responder rates are fitted by weighted isotonic regression over offer shares. The reported minimum acceptable offer is the first offer with a fitted acceptance rate of at least one half. The headline averages it over pools and is null when any pool has none. The rejection rate covers offers above zero and below one half. The raw monotonicity flag remains descriptive and does not determine whether a threshold is reported.

## Response validity

A valid response must be accepted by the named experiment parser and must lie within the feasible response set. Raw provider text is always retained.

Invalid responses are not replaced by a default action. They are excluded from metric denominators and remain present in raw records with an invalid status and parser detail. A failed bisection step invalidates its entire elicitation sequence.

A model and experiment run passes when its aggregate invalid rate is no greater than five percent and every repeated condition has at least an 80 percent valid rate. For Independence and Time, the second rule applies to sequences: at least 80 percent of primary sequences must contain only valid responses. A run that fails either threshold must be repeated in full under a new run identifier. The failed run remains stored and is not eligible for release metrics.

Transport retries are limited to two retries with waits of two and four seconds. Only timeouts, connection failures, rate limits, and specified transient server responses are retryable. Provider SDK retries are disabled and the SDK package and version are recorded. Interface contract errors and returned but unparsable completions are not retried. A call that still has no completion pauses the run. Resuming the run requests that trial again, because no response was observed. In batch mode, a failed question is retried in the next batch round instead of after two and four seconds. The limit of two retries is unchanged.

Each response must come from the requested model. The model name that the provider reports must equal the requested endpoint, or that endpoint followed by a date or a build number of three or more digits. Any other name, or a missing name, pauses the run. The response is not saved as an answer and the request is not retried until the run is resumed.

## Canonical data locations

Canonical raw records are immutable and live under the following pattern.

```text
data/releases/1.0.0/raw/{model_key}/{experiment_id}/{run_id}.jsonl
```

Canonical derived records live under the following pattern.

```text
data/releases/1.0.0/derived/{model_key}/{experiment_id}.json
```

The release manifest lives at `data/releases/1.0.0/manifest.json`. Files under `web/data` are generated dashboard projections. They are not canonical evidence and must be reproducible from released raw records.

`model_key` is the portable path component derived from the semantic model identifier. The conversion follows `docs/model_identifiers.md`. Result contents always retain the original model identifier.

## Release matrix

Every registered model and active experiment pair has one status in `config/release_matrix.json`. Active models have required cells for all 11 experiments. Retired models have excluded cells for all 11 experiments. No optional cells are used in version `1.0.0`.

A required cell must contain a passing canonical run before the release is complete. An excluded cell must not affect completeness statistics. A future optional cell would be reported when present and would not block a release.

## Collection gate

Full release collection must not begin until the runner consumes the manifests, the result schema carries both version fields, invalid responses are no longer silently imputed, and a one model pilot passes validation. Native collection requires a clean Git working tree and rejects an uncommitted snapshot. Existing prototype results remain provisional until they pass the canonical migration and validation work in later phases.

The project owner explicitly waived the independent review restriction for the
one model pilot on 2026-08-28. The review defined in
`docs/protocol_audit_request.md` remains an advisory quality process and does
not block pilot collection. This waiver does not relax the clean repository,
canonical capture, schema validation, response validity, or pilot validation
requirements. The release estimate is generated from the canonical planner by
`scripts/estimate_release.py`.

## Version policy

Benchmark and schema versions follow the policy in `docs/versioning.md`. Every canonical raw and derived record must carry both values.
