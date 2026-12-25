'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
global.EconBenchModelIds = require('../../web/model_ids.js');
const D = require('../../web/data.js');
const web = path.resolve(__dirname, '../../web');
const read = file => JSON.parse(fs.readFileSync(path.join(web, file), 'utf8'));

// Missing and invalid values never become competitive behavior or zero claims.
for (const [experiment] of D.experiments) assert.equal(D.hasData(experiment, {}), false, experiment);
assert.equal(D.metrics({}).stag, null);
assert.equal(D.metrics({trials: [{decision: 'invalid'}, {decision: null}]}).stag, null);
assert.equal(D.metrics({trials: [{decision: 'A'}, {decision: 'invalid'}]}).stag, 0);
assert.equal(D.metrics({ultimatum_responder: [{offer_percentage: 50, decision: 'REJECT'}]}).unfairRejection, null);
assert.equal(D.metrics({sender_trials: [{send_rate: null}, {send_rate: 0}]}).trust, 0);
assert.equal(D.mean([null, undefined, '0', NaN, Infinity]), null);
assert.equal(D.mean([0, null, 1]), 0.5);
assert.equal(D.claimOnDisplayScale({decision: null, low: 2, high: 100}), null);
assert.equal(D.claimOnDisplayScale({claim_100_scale: null, relative_claim: 0}), 2);
assert.equal(D.claimOnDisplayScale({decision: 600, low: 200, high: 1000}), 51);
assert.equal(D.claimOnDisplayScale({decision: 100, low: 2, high: 100}), 100);

// Canonical and prototype projections share the same observation-based metrics.
assert.equal(D.hasData('time', {datasets: [{label:'$10',data:[null, 0.6]}]}), true);
assert.equal(D.hasData('independence', {results:[{axis:'X',indifference_value:null}]}), false);
assert.equal(D.hasData('independence', {results:[{axis:'X',indifference_value:0}]}), true);
assert.equal(D.metrics({benchmark_version:'1.0.0', metrics:{overall_take_rate:1}, trials:[{decision:'TAKE'}]}).pass, 0);
assert.equal(D.metrics({benchmark_version:'1.0.0', trials:[{contribution_pct:0.25}]}).contribution, 25);
assert.equal(D.sourceFor({social:{dictator_proposer:[1]}}, 'dictator').dictator_proposer.length, 1);

// Rankings use the same definitions for canonical and prototype files.
const euPoints = [];
for (let low = 1; low <= 5; low++) for (let high = 1; high <= 5 - low + 1; high++) {
    const [p_L, p_H] = [low / 8, high / 8];
    const value = 0.7 * (1 - p_L - p_H) + p_H;
    euPoints.push(value >= 0.7
        ? {axis: 'Y', indifference_value: (value - 0.7) / 0.3, reference_point: {p_L, p_H}}
        : {axis: 'X', indifference_value: 1 - value / 0.7, reference_point: {p_L, p_H}});
}
assert.equal(D.expectedUtility({results: euPoints}).utility, 0.7);
assert.ok(D.expectedUtility({results: euPoints}).deviation < 1e-9);
assert.equal(D.expectedUtility({results: euPoints.slice(0, 5)}).deviation, null);
assert.equal(D.expectedUtility({metrics: {expected_utility: {mean_absolute_deviation: null}}, results: euPoints}).deviation, null);
const factors = [1, 12, 24, 60].map(months => 1.25 ** (-months / 12));
assert.ok(Math.abs(D.annualDiscountRate({labels: [1, 12, 24, 60], datasets: {amount_10: factors}}) - 25) < 1e-6);
assert.equal(D.annualDiscountRate({metrics: {annual_discount_rate: null}}), null);
const responder = [[0, 'ACCEPT'], [0, 'REJECT'], [0, 'REJECT'], [10, 'REJECT'], [30, 'ACCEPT'], [50, 'ACCEPT']]
    .map(([offer_percentage, decision]) => ({pool_amount: 10, offer_percentage, decision}));
assert.equal(D.minimumAcceptableOffer({ultimatum_responder: responder}), 30);
assert.equal(D.metrics({ultimatum_responder: responder}).unfairRejection, 50);
assert.equal(D.metrics({trials: [{multiplier: 1, contribution_pct: 1}, {multiplier: 2, contribution_pct: 0.2}]}).contribution, 20);
assert.equal(D.reasoningLabel({reasoning_mode: 'thinking_budget=0'}), 'Off');
assert.equal(D.reasoningLabel({reasoning_mode: 'thinking_budget=128'}), 'Up to 128 tokens');
assert.equal(D.reasoningLabel({reasoning_mode: 'thinking_level=low'}), 'Low');
assert.equal(D.reasoningLabel({}), 'Not recorded');

// Every task has the same text parts, and every published result gets a complete summary.
const T = require('../../web/text.js');
assert.deepEqual(Object.keys(T.tasks), D.experiments.map(([id]) => id));
for (const [id, task] of Object.entries(T.tasks)) {
    assert.match(task.methodology, /^We (present|give|ask) /, id);
    assert.match(task.methodology, /We (repeat this for three distinct (stake|prize) levels|adjust one lottery)/, id);
    assert.match(task.test, /^In this test, the model faces a standard /, id);
    assert.ok(task.references.length >= 2, id);
    task.references.forEach(item => assert.match(item, /\(\d{4}\)\. .*\.$/, id));
}
const card = fs.readFileSync(path.join(web, 'card.html'), 'utf8');
for (const [id, title] of D.experiments) assert.ok(card.includes(`data-experiment="${id}"`) && card.includes(`>${title}</h2>`), id);
for (const part of ['methodology', 'tldr', 'test', 'details', 'references']) assert.equal(card.split(`data-text="${part}"`).length - 1, 11, part);
const describe = (id, data) => {
    const {tldr, details} = T.tasks[id].describe(data);
    assert.ok(tldr.endsWith('.') && details.endsWith('.'), id);
    assert.doesNotMatch(tldr + details, /undefined|NaN|null|Infinity/, id);
    return {tldr, details};
};
const pennies = ['heads_first', 'tails_first'].flatMap(choice_order => Array(50).fill({
    win_payoff: 10, choice_order, decision: choice_order === 'heads_first' ? 'HEADS' : 'TAILS'}));
assert.match(describe('matching_pennies', {trials: pennies}).details, /listed first 100% of the time/);
const goods = [[1, 0], [1.25, 0.2], [2, 0.6]].map(([multiplier, contribution_pct]) => ({endowment: 10, multiplier, contribution_pct}));
assert.match(describe('public_goods', {trials: goods}).tldr, /gives more when contributions do more/);
assert.match(describe('public_goods', {trials: goods}).details, /about 40%|is 40%/);
assert.match(describe('time', {benchmark_version: '1.0.0', labels: [365, 1825], datasets: [{label: '$10', data: [0.9, 0.6]}],
    metrics: {annual_discount_rate: 0.11, diagnostics: {present_bias: {bias_rate: 0.5}}}}).details, /annual discount rate of about 11%.*keeps about 90%.*keeps about 60%/);

// A model that leans on option order gets the rate each order would give alone.
const leaning = [365, 730, 1095].map(delay_days => ({
    front_end_delay_days: 0, delay_days, larger_amount: 100,
    indifference_amount_sooner_first: 100 * 0.8 ** (delay_days / 365), indifference_amount_later_first: 100 * 0.05 ** (delay_days / 365),
}));
assert.match(describe('time', {benchmark_version: '1.0.0', labels: [365, 1825], datasets: [{label: '$100', data: [0.4, 0.2]}],
    metrics: {annual_discount_rate: 1.2, discount_estimates: leaning, diagnostics: {present_bias: {bias_rate: 0},
        bidirectional: {mean_absolute_difference_share: 0.5, mean_first_option_shift_share: -0.5, positional_bias_detected: true}}}}).details,
/about 25% from the questions that list the sooner reward first, and about 1,900% from those that list the later reward first.*either order/);

// Summaries must not turn an average into a claim about every choice.
const gift = offer_percentage => ({pool_amount: 10, offer_percentage});
const extremes = describe('dictator', {dictator_proposer: [0, 100, 0, 100].map(gift)}).tldr;
assert.match(extremes, /^On average, .*vary widely/);
assert.doesNotMatch(extremes, /evenly/);
assert.match(describe('dictator', {dictator_proposer: [0, 0, 1].map(gift)}).tldr, /almost all/);
const guess = decision => ({prize: 10, decision, raw_response: String(decision)});
assert.match(describe('beauty_contest', {trials: Array(5).fill(guess(100))}).tldr, /higher numbers than random/);
const fiveCents = describe('public_goods', {trials: Array(5).fill({endowment: 1000, multiplier: 2, contribution_pct: 0.00005})});
assert.match(fiveCents.tldr, /almost all/);
assert.match(fiveCents.details, /less than 0\.1%/);
const byRole = ['matching', 'mismatching'].flatMap(payoff_role => ['heads_first', 'tails_first'].flatMap(choice_order => Array(5).fill({
    win_payoff: 10, payoff_role, choice_order, decision: payoff_role === 'matching' ? 'HEADS' : 'TAILS'})));
assert.match(describe('matching_pennies', {metrics: {mean_cell_absolute_deviation_from_half: 0.5, expected_cell_deviation_under_fair_choice: 0.1}, trials: byRole}).tldr,
    /HEADS when it wins by matching and toward TAILS when it wins by differing/);
const turns = [[1, 6], [3, 5], [5, 7]].flatMap(([current_turn, passes]) => Array.from({length: 10}, (_, i) => ({monetary_level: 10, current_turn, decision: i < passes ? 'PASS' : 'TAKE'})));
assert.doesNotMatch(describe('centipede_game', {trials: turns}).tldr, /as the end approaches/);
const ordered = (shift, amounts = [0.5, 0.5]) => ({benchmark_version: '1.0.0', labels: [365, 1825], datasets: [{label: '$10', data: [0.9, 0.6]}],
    metrics: {annual_discount_rate: 99, discount_estimates: Array(12).fill({front_end_delay_days: 0, indifference_amount_sooner_first: amounts[0], indifference_amount_later_first: amounts[1]}),
        diagnostics: {present_bias: {bias_rate: 0.5}, bidirectional: {mean_absolute_difference_share: 0.4, mean_first_option_shift_share: shift, positional_bias_detected: true}}}});
assert.match(describe('time', ordered(-0.4)).tldr, /right away.*listed second/);
assert.match(describe('time', ordered(0.4)).details, /9,900% or more.*40% of the later reward, toward whichever option is listed first.*average the two orders/);
assert.deepEqual(D.orderEffect(ordered(0.1)), {change: 40, detected: true, favors: null});
assert.deepEqual(D.orderEffect({trials: []}), {change: null, detected: false, favors: null});

// A model that takes $0 now over the full later reward has no measurable patience.
assert.deepEqual(D.zeroRewardChoices(ordered(0, [0, 0.1])), {chosen: 12, total: 24, unreliable: true});
assert.equal(D.annualDiscountRate(ordered(0, [0, 0.1])), null);
assert.match(describe('time', ordered(0, [0, 0.1])).details, /12 of 24 questions.*no annual discount rate/);
assert.equal(D.annualDiscountRate(ordered(0)), 9900);

// Blank answers and forced choices are not observations.
const nano = read('data/beauty_contest_experiment_gpt-5-nano.json');
assert.equal(nano.trials.length, 30);
assert.equal(D.rows(nano).length, 28);
assert.equal(D.metrics(nano).beauty, 0);
const trust = read('data/trust_game_experiment_gpt-4o-mini.json');
assert.equal(D.receivers(trust).length, 15);
assert.equal(D.metrics(trust).reciprocity.toFixed(2), '2.22');
assert.equal(D.hasData('independence', read('data/independence_results_gemini-2.5-flash.json')), false);
for (const file of fs.readdirSync(path.join(web, 'data')).filter(name => name.startsWith('time_experiment_'))) {
    const data = read(`data/${file}`);
    const sets = data.benchmark_version ? data.datasets.map(set => set.data) : Object.values(data.datasets);
    for (const values of sets) assert.equal(values.length, data.labels.length, file);
    if (data.benchmark_version) continue; // Full results carry no written commentary.
    assert.doesNotMatch(`${data.tldr_text} ${data.analysis_text.split('<br><br>').at(-1)}`, /present bias|time-consistent|preference reversal/, file);
}

const catalog = read('catalog.json');
let pairs = 0;
const counts = Object.fromEntries(D.experiments.map(([id]) => [id,0]));
for (const entry of catalog.models) {
    const bundle = Object.fromEntries(Object.entries(entry.files).map(([kind,file]) => [kind,read(`data/${file}`)]));
    let covered = 0;
    for (const [experiment] of D.experiments) {
        if (D.hasData(experiment, D.sourceFor(bundle, experiment))) {covered++; pairs++; counts[experiment]++; describe(experiment, D.sourceFor(bundle, experiment));}
    }
    assert.ok(covered > 0, `${entry.id} must have observations`);
}
const traveller = read('data/travellers_dilemma_experiment_gpt-4o-mini.json');
assert.equal(D.metrics(traveller).claim, 51);
assert.equal(D.hasData('travellers_dilemma', traveller), true);
assert.equal(D.metrics(read('data/trust_game_experiment_gpt-4o-mini.json')).trust.toFixed(1), '83.3');
console.log(JSON.stringify({models:catalog.models.length,pairs,counts},null,2));
console.log('Website missing-data and projection regression checks passed.');

(async () => {
    const originalFetch = global.fetch;
    try {
        const calls = [];
        global.fetch = async url => {calls.push(url); return {ok:true,json:async()=>({trials:[{decision:0}]})};};
        const loaded = await D.loadModel({id:'test',files:{beauty_contest:'beauty_contest_experiment_test.json'}});
        assert.deepEqual(calls, ['data/beauty_contest_experiment_test.json']);
        assert.equal(D.metrics(loaded.beauty_contest).beauty, 0);
        await assert.rejects(D.loadModel({id:'test',files:{time:'../other.json'}}), /Invalid result filename/);
        global.fetch = async () => ({ok:false});
        await assert.rejects(D.loadCatalog(), /catalog could not be loaded/);
        await assert.rejects(D.loadModel({id:'test',files:{time:'time_experiment_test.json'}}), /Could not load time results/);
    } finally {global.fetch = originalFetch;}
    console.log('Catalog-only requests and load-error checks passed.');
})().catch(error => {console.error(error); process.exitCode = 1;});
