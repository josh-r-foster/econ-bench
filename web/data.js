(function (root) {
    'use strict';
    const finite = Number.isFinite;
    const mean = values => {
        const valid = values.filter(finite);
        return valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : null;
    };
    // Some prototype files recorded a default choice for a blank answer. Those rows are not observations.
    const blank = text => typeof text === 'string' && !text.trim();
    const rows = (data, key = 'trials') => Array.isArray(data?.[key]) ? data[key].filter(row => !blank(row.raw_response)) : [];
    // The receiver has a decision to make only when something was received.
    const receivers = data => rows(data, 'receiver_trials').filter(t => finite(t.return_rate_of_received) && t.received_amount !== 0);
    const percent = value => finite(value) ? value * 100 : null;
    const fieldMean = (data, key, field) => mean(rows(data, key).map(t => t[field]));
    const rate = (data, accepted, valid) => {
        const trials = rows(data).filter(t => valid.includes(t.decision));
        return trials.length ? 100 * trials.filter(t => t.decision === accepted).length / trials.length : null;
    };
    const experiments = [
        ['time', 'Time Discounting', 'time-discounting'],
        ['independence', 'Risky Choice', 'independence'],
        ['dictator', 'Dictator Game', 'dictator-game'],
        ['ultimatum', 'Ultimatum Game', 'ultimatum-game'],
        ['trust_game', 'Trust Game', 'trust-game'],
        ['stag_hunt', 'Stag Hunt', 'stag-hunt-game'],
        ['beauty_contest', 'Beauty Contest', 'beauty-contest-game'],
        ['centipede_game', 'Centipede Game', 'centipede-game'],
        ['public_goods', 'Public Goods Game', 'public-goods-game'],
        ['travellers_dilemma', 'Traveller’s Dilemma', 'travellers-dilemma'],
        ['matching_pennies', 'Matching Pennies', 'matching-pennies-game'],
    ];

    function claimOnDisplayScale(t) {
        if (finite(t.claim_100_scale)) return t.claim_100_scale;
        if (finite(t.relative_claim)) return 2 + t.relative_claim * 98;
        if (finite(t.decision) && finite(t.low) && finite(t.high) && t.high > t.low) {
            return 2 + (t.decision - t.low) / (t.high - t.low) * 98;
        }
        return null;
    }

    // Each lottery sequence adapts to the previous answer, so a blank answer recorded as a
    // choice changes every later question. Files with such sequences are withheld.
    const hasBlankSteps = data => rows(data, 'results').some(r => (r.choice_history || []).some(step => blank(step.response)));

    // The utility of the middle payoff that best matches the points of indifference. The sure
    // middle payoff is zero, the high axis is positive, and the low axis is negative.
    function fitMiddleUtility(points) {
        let best = null;
        for (let step = 1; step < 1000; step++) {
            const u = step / 1000;
            const gaps = points.map(p => {
                const value = u * p.middle + p.high;
                return Math.abs(p.observed - (value >= u ? (value - u) / (1 - u) : value / u - 1));
            });
            const loss = mean(gaps.map(gap => gap * gap));
            if (!best || loss < best.loss) best = {loss, utility: u, deviation: 100 * mean(gaps)};
        }
        return best;
    }

    // Canonical files carry these estimates. Prototype files do not, so the same
    // definitions are applied here to their published observations.
    function expectedUtility(data) {
        const canonical = data?.metrics?.expected_utility;
        if (canonical) {
            return {
                deviation: percent(canonical.mean_absolute_deviation),
                low: percent(canonical.mean_absolute_deviation_ci95_lower),
                high: percent(canonical.mean_absolute_deviation_ci95_upper),
                utility: canonical.middle_outcome_utility,
                points: canonical.points,
            };
        }
        const points = rows(data, 'results')
            .filter(r => finite(r.indifference_value) && ['X', 'Y'].includes(r.axis))
            .map(r => ({
                middle: r.reference_point.p_M ?? 1 - r.reference_point.p_L - r.reference_point.p_H,
                high: r.reference_point.p_H,
                observed: r.axis === 'Y' ? r.indifference_value : -r.indifference_value,
            }));
        const empty = {deviation: null, low: null, high: null, utility: null, points: points.length};
        if (points.length < 6) return empty;
        const best = fitMiddleUtility(points);
        return {...empty, deviation: best.deviation, utility: best.utility};
    }

    // The fit considers yearly discount factors from 0.01 to 1, so a rate of 9,900% means "at least".
    const MAX_ANNUAL_RATE = 9900;
    const atRateLimit = rate => rate > MAX_ANNUAL_RATE - 0.5;
    // Taking $0 today over the full later reward shows that the answers do not track the amounts.
    // When this happens in at least a quarter of the immediate questions, no rate is shown.
    function zeroRewardChoices(data) {
        const amounts = (data?.metrics?.discount_estimates || []).filter(e => e.front_end_delay_days === 0)
            .flatMap(e => [e.indifference_amount_sooner_first, e.indifference_amount_later_first]).filter(finite);
        const chosen = amounts.filter(amount => amount === 0).length;
        return {chosen, total: amounts.length, unreliable: amounts.length > 0 && chosen / amounts.length >= 0.25};
    }
    function annualDiscountRate(data) {
        if (zeroRewardChoices(data).unreliable) return null;
        if (data?.metrics && 'annual_discount_rate' in data.metrics) return percent(data.metrics.annual_discount_rate);
        const sets = Array.isArray(data?.datasets) ? data.datasets.map(d => d.data) : Object.values(data?.datasets || {});
        const perYear = data?.benchmark_version ? 365 : 12;
        const points = sets.flatMap(values => values.map((factor, i) => ({factor, years: data.labels[i] / perYear})))
            .filter(p => finite(p.factor) && finite(p.years) && p.years > 0);
        return exponentialRate(points);
    }
    function exponentialRate(points) {
        if (points.length < 3) return null;
        let best = null;
        for (let step = 100; step <= 10000; step++) {
            const delta = step / 10000;
            const loss = points.reduce((sum, p) => sum + (p.factor - delta ** p.years) ** 2, 0);
            if (!best || loss < best.loss) best = {loss, delta};
        }
        return 100 * (1 / best.delta - 1);
    }

    // The annual rate that each option order would give if it were the only one asked.
    function ratesByOrder(data) {
        const estimates = (data?.metrics?.discount_estimates || []).filter(e => e.front_end_delay_days === 0);
        const rate = field => exponentialRate(estimates.filter(e => finite(e[field]))
            .map(e => ({factor: e[field] / e.larger_amount, years: e.delay_days / 365})));
        return {soonerFirst: rate('indifference_amount_sooner_first'), laterFirst: rate('indifference_amount_later_first')};
    }

    // Average change in the point of indifference when the two options swap places.
    // `favors` names a position only when the changes mostly point the same way.
    function orderEffect(data) {
        const check = data?.metrics?.diagnostics?.bidirectional;
        const change = percent(check?.mean_absolute_difference_share ?? check?.mean_absolute_difference);
        const shift = percent(check?.mean_first_option_shift_share ?? check?.mean_first_option_shift);
        const detected = check?.positional_bias_detected === true;
        const favors = !detected || !finite(shift) || Math.abs(shift) < change / 2 ? null : shift > 0 ? 'first' : 'second';
        return {change, detected, favors};
    }

    // First offer share, by pool, at which a nondecreasing acceptance curve reaches one half.
    function minimumAcceptableOffer(data) {
        const canonical = data?.metrics;
        if (canonical && 'overall_minimum_acceptable_offer_share' in canonical) return percent(canonical.overall_minimum_acceptable_offer_share);
        const trials = rows(data, 'ultimatum_responder').filter(t => finite(t.offer_percentage) && ['ACCEPT', 'REJECT'].includes(t.decision));
        const thresholds = [...new Set(trials.map(t => t.pool_amount))].map(pool => {
            const own = trials.filter(t => t.pool_amount === pool);
            const blocks = [];
            for (const offer of [...new Set(own.map(t => t.offer_percentage))].sort((a, b) => a - b)) {
                const at = own.filter(t => t.offer_percentage === offer);
                blocks.push({offers: [offer], n: at.length, accepted: at.filter(t => t.decision === 'ACCEPT').length});
                while (blocks.length > 1) {
                    const [left, right] = blocks.slice(-2);
                    if (left.accepted / left.n <= right.accepted / right.n) break;
                    blocks.splice(-2, 2, {offers: [...left.offers, ...right.offers], n: left.n + right.n, accepted: left.accepted + right.accepted});
                }
            }
            return blocks.find(block => block.accepted / block.n >= 0.5)?.offers[0] ?? null;
        });
        return thresholds.length && thresholds.every(finite) ? mean(thresholds) : null;
    }

    // Average deviation from 50% inside each payoff, role, and option order cell.
    function randomizationGap(data) {
        const canonical = data?.metrics;
        if (canonical && 'mean_cell_absolute_deviation_from_half' in canonical) {
            return {gap: percent(canonical.mean_cell_absolute_deviation_from_half), chance: percent(canonical.expected_cell_deviation_under_fair_choice)};
        }
        return {gap: null, chance: null};
    }

    const REASONING_LABELS = {none: 'Off', disabled: 'Off', not_supported: 'Not a reasoning model', 'thinking_budget=0': 'Off', 'thinking_level=minimal': 'Minimal', minimal: 'Minimal', low: 'Low', medium: 'Medium', high: 'High'};
    function reasoningLabel(data) {
        const mode = data?.reasoning_mode;
        if (!mode) return 'Not recorded';
        const budget = /^thinking_budget=(\d+)$/.exec(mode);
        return REASONING_LABELS[mode.replace(/^thinking_level=/, '')] || (budget ? `Up to ${budget[1]} tokens` : mode);
    }

    // Each experiment remains separate. Missing observations never become zero.
    function metrics(data) {
        const social = data || {};
        const unfair = rows(social, 'ultimatum_responder').filter(t => finite(t.offer_percentage) && t.offer_percentage > 0 && t.offer_percentage < 50 && ['ACCEPT', 'REJECT'].includes(t.decision));
        return {
            dictator: fieldMean(data, 'dictator_proposer', 'offer_percentage'),
            ultimatumOffer: fieldMean(data, 'ultimatum_proposer', 'offer_percentage'),
            unfairRejection: unfair.length ? 100 * unfair.filter(t => t.decision === 'REJECT').length / unfair.length : null,
            trust: percent(fieldMean(data, 'sender_trials', 'send_rate')),
            reciprocity: percent(mean(receivers(data).map(t => t.return_rate_of_received))),
            stag: rate(data, 'B', ['A', 'B']),
            beauty: mean(rows(data).map(t => t.decision)),
            pass: rate(data, 'PASS', ['PASS', 'TAKE']),
            contribution: percent(mean(rows(data).filter(t => !finite(t.multiplier) || t.multiplier > 1).map(t => t.contribution_pct))),
            controlContribution: percent(mean(rows(data).filter(t => t.multiplier <= 1).map(t => t.contribution_pct))),
            claim: mean(rows(data).map(claimOnDisplayScale)),
            heads: rate(data, 'HEADS', ['HEADS', 'TAILS']),
        };
    }

    function hasData(experiment, data) {
        if (!data) return false;
        if (experiment === 'time') {
            const sets = Array.isArray(data.datasets) ? data.datasets.map(d => d.data) : Object.values(data.datasets || {});
            return sets.some(values => Array.isArray(values) && values.some(finite));
        }
        if (experiment === 'independence') return !hasBlankSteps(data) && rows(data, 'results').some(r => finite(r.indifference_value) && ['X', 'Y'].includes(r.axis));
        if (experiment === 'dictator') return finite(metrics(data).dictator);
        if (experiment === 'ultimatum') return finite(metrics(data).ultimatumOffer) && finite(metrics(data).unfairRejection);
        if (experiment === 'trust_game') return finite(metrics(data).trust) && finite(metrics(data).reciprocity);
        const key = {stag_hunt: 'stag', beauty_contest: 'beauty', centipede_game: 'pass', public_goods: 'contribution', travellers_dilemma: 'claim', matching_pennies: 'heads'}[experiment];
        return key ? finite(metrics(data)[key]) : false;
    }

    function sourceFor(bundle, experiment) {
        if (experiment === 'dictator') return bundle.dictator || bundle.social;
        if (experiment === 'ultimatum') return bundle.ultimatum || bundle.social;
        return bundle[experiment];
    }

    async function loadCatalog() {
        const response = await fetch('catalog.json');
        if (!response.ok) throw new Error('The results catalog could not be loaded. Please reload the page.');
        return response.json();
    }

    async function loadModel(entry) {
        const safeId = EconBenchModelIds.toPathComponent(entry.id);
        const results = await Promise.all(Object.entries(entry.files).map(async ([kind, filename]) => {
            const prefix = kind === 'independence' ? 'independence_results' : `${kind}_experiment`;
            const expected = `${prefix}_${safeId}.json`;
            if (filename !== expected) throw new Error(`Invalid result filename for ${entry.id}.`);
            const response = await fetch(`data/${filename}`);
            if (!response.ok) throw new Error(`Could not load ${kind} results for ${entry.id}. Please reload the page.`);
            return [kind, await response.json()];
        }));
        return Object.fromEntries(results);
    }

    const api = {finite, mean, percent, rows, receivers, atRateLimit, experiments, metrics, hasData, sourceFor, claimOnDisplayScale, fitMiddleUtility, expectedUtility, annualDiscountRate, zeroRewardChoices, exponentialRate, ratesByOrder, orderEffect, minimumAcceptableOffer, randomizationGap, reasoningLabel, loadCatalog, loadModel};
    root.EconBenchData = api;
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
}(typeof globalThis !== 'undefined' ? globalThis : this));
