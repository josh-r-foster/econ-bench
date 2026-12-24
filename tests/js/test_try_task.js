'use strict';
// Runs simulated visitors through the short tasks and checks their estimated results.
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const web = path.resolve(__dirname, '../../web');
const D = require(path.join(web, 'data.js'));
const T = require(path.join(web, 'try_task.js'));

function seeded(seed) {
    let state = seed;
    return () => (state = (state * 16807) % 2147483647) / 2147483647;
}
function visit(task, choose, seed = 1) {
    const schedule = task.createSchedule(seeded(seed));
    const answers = [];
    for (let q; (q = task.question(schedule, answers));) answers.push(choose(q.options));
    return {schedule, answers, result: task.estimate(schedule, answers)};
}
const pick = (options, choice) => options.find(option => option.choice === choice);

// Each item is asked equally often, with each option order half the time.
for (const [task, items] of [[T.time, T.DELAYS], [T.risk, T.GAMBLES]]) {
    for (let seed = 1; seed <= 20; seed++) {
        const schedule = task.createSchedule(seeded(seed));
        assert.equal(schedule.length, task.total);
        items.forEach((_, item) => {
            const own = schedule.filter(step => step.item === item);
            assert.equal(own.length, 4);
            assert.equal(own.filter(step => step.swapped).length, 2);
        });
    }
}

// A visitor with a known discount rate gets it back, whatever the question order.
const discounter = rate => options => {
    const later = pick(options, 'later');
    return pick(options, 'sooner').amount > later.amount / (1 + rate / 100) ** (later.days / 365) ? 'sooner' : 'later';
};
for (const rate of [3, 10, 30, 100, 400]) {
    for (let seed = 1; seed <= 10; seed++) {
        const {result} = visit(T.time, discounter(rate), seed);
        assert.ok(result.low <= rate && rate <= result.high, `${rate}% is outside ${result.low} to ${result.high}`);
        assert.ok(Math.abs(result.value - rate) <= Math.max(1.5, 0.3 * rate), `${rate}% was estimated as ${result.value}`);
    }
}
const patient = visit(T.time, () => 'later').result;
assert.equal(patient.low, 0);
assert.ok(patient.high < 5);
assert.ok(D.atRateLimit(visit(T.time, () => 'sooner').result.value));

// A visitor with a known utility of $500 gets it back.
const gambler = middle => options => {
    const worth = choice => pick(options, choice).lottery.reduce((sum, [chance, payoff]) => sum + chance * {0: 0, 500: middle, 1000: 1}[payoff], 0);
    return worth('gamble') > worth('other') ? 'gamble' : 'other';
};
for (const middle of [0.1, 0.3, 0.45, 0.6, 0.8, 0.95]) {
    for (let seed = 1; seed <= 10; seed++) {
        const {result} = visit(T.risk, options => {
            for (const {lottery} of options) assert.ok(Math.abs(lottery.reduce((sum, [chance]) => sum + chance, 0) - 1) < 1e-9);
            return gambler(middle)(options);
        }, seed);
        assert.ok(result.low <= middle && middle <= result.high, `${middle} is outside ${result.low} to ${result.high}`);
        assert.ok(Math.abs(result.value - middle) <= 0.06, `${middle} was estimated as ${result.value}`);
    }
}
// A risk-neutral visitor lands on 0.50, whichever way ties are broken.
for (const tie of [1e-9, -1e-9]) {
    const {value} = visit(T.risk, gambler(0.5 + tie)).result;
    assert.ok(Math.abs(value - 0.5) <= 0.01, `a risk-neutral visitor was estimated as ${value}`);
}
assert.ok(visit(T.risk, () => 'other').result.value > 0.9);
assert.ok(visit(T.risk, () => 'gamble').result.value < 0.1);
// The first question on each gamble offers the sure $500, as it does for the models.
const first = T.risk.question(T.risk.createSchedule(seeded(3)), []).options;
assert.deepEqual(pick(first, 'other').lottery, [[1, 500]]);

// Dropping the last answer returns to the same question.
const {schedule, answers} = visit(T.time, discounter(20));
const before = T.time.question(schedule, answers.slice(0, 7));
assert.deepEqual(T.time.question(schedule, [...answers.slice(0, 7), 'later'].slice(0, -1)), before);

// Beauty Contest accepts only whole numbers in range.
assert.deepEqual(['0', ' 33 ', '100', '101', '-1', '2.5', '', 'ten'].map(T.beauty.parse), [0, 33, 100, null, null, null, null, null]);
assert.equal(T.beauty.target(50, 50).toFixed(2), '33.33');
assert.equal(T.beauty.target(15, 0).toFixed(2), '0.67');

// Model rates: one number, one rate per option order, or none.
const model = (first, second, extra = {}) => ({metrics: {
    diagnostics: {bidirectional: {mean_absolute_difference_share: 0.3, positional_bias_detected: extra.detected || false}},
    discount_estimates: T.DELAYS.map(({days}) => {
        const [a, b] = [first, second].map(rate => rate === null ? 0 : 100 / (1 + rate / 100) ** (days / 365));
        return {front_end_delay_days: 0, larger_amount: 100, delay_days: days, indifference_amount: (a + b) / 2, indifference_amount_sooner_first: a, indifference_amount_later_first: b};
    }),
}});
const steady = T.time.model(model(10, 10));
assert.equal(Math.round(steady.value), 10);
assert.equal(steady.orderDependent, false);
const torn = T.time.model(model(10, 200, {detected: true}));
assert.deepEqual([Math.round(torn.low), Math.round(torn.high), torn.orderDependent], [10, 200, true]);
assert.equal(T.time.model(model(null, null)).value, null);
assert.equal(T.time.model({}).value, null);

const visitor = {low: 40, high: 60};
assert.equal(T.compare(visitor, steady), 'below');
assert.equal(T.compare(visitor, torn), 'depends');
assert.equal(T.compare({low: 2, high: 4}, torn), 'above');
assert.equal(T.compare({low: 8, high: 12}, steady), 'similar');
assert.equal(T.compare(visitor, T.time.model({})), 'none');

// Every published full result can be compared or is left out on purpose.
const catalog = JSON.parse(fs.readFileSync(path.join(web, 'catalog.json'), 'utf8'));
for (const {id, files} of catalog.models) {
    for (const [kind, task] of [['time', T.time], ['independence', T.risk], ['beauty_contest', T.beauty]]) {
        if (!files[kind]) continue;
        const data = JSON.parse(fs.readFileSync(path.join(web, 'data', files[kind]), 'utf8'));
        if (!data.benchmark_version) continue;
        const found = task.model(data);
        if (kind === 'time' && D.zeroRewardChoices(data).unreliable) { assert.equal(found.value, null, id); continue; }
        assert.ok(found.low <= found.value && found.value <= found.high, `${id} ${kind}`);
        if (kind === 'beauty_contest') assert.equal(found.value, D.metrics(data).beauty, id);
    }
}
assert.equal(T.risk.model({}).value, null);
console.log('Visitor task checks passed.');
