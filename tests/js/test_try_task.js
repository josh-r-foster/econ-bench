'use strict';
// Runs simulated visitors through the short Time Discounting task and checks their estimated rates.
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
function visit(choose, seed = 1) {
    const schedule = T.createSchedule(seeded(seed));
    const answers = [];
    for (let q; (q = T.question(schedule, answers));) answers.push(choose(q));
    return {schedule, answers, result: T.estimate(schedule, answers)};
}
const discounter = rate => ({options}) => {
    const [sooner, later] = ['sooner', 'later'].map(choice => options.find(option => option.choice === choice));
    return sooner.amount > later.amount / (1 + rate / 100) ** (later.days / 365) ? 'sooner' : 'later';
};

// Each delay is asked equally often, with each option order half the time.
for (let seed = 1; seed <= 20; seed++) {
    const schedule = T.createSchedule(seeded(seed));
    assert.equal(schedule.length, T.TOTAL);
    T.DELAYS.forEach((_, delay) => {
        const own = schedule.filter(step => step.delay === delay);
        assert.equal(own.length, 4);
        assert.equal(own.filter(step => step.laterFirst).length, 2);
    });
}

// A visitor with a known rate gets it back, whatever the question order.
for (const rate of [3, 10, 30, 100, 400]) {
    for (let seed = 1; seed <= 10; seed++) {
        const {result} = visit(discounter(rate), seed);
        assert.ok(result.low <= rate && rate <= result.high, `${rate}% is outside ${result.low} to ${result.high}`);
        assert.ok(Math.abs(result.rate - rate) <= Math.max(1.5, 0.3 * rate), `${rate}% was estimated as ${result.rate}`);
    }
}

// One-sided answers reach the ends of the scale without failing.
const patient = visit(() => 'later').result;
assert.equal(patient.alwaysLater, true);
assert.equal(patient.low, 0);
assert.ok(patient.high < 5);
const impatient = visit(() => 'sooner').result;
assert.equal(impatient.alwaysLater, false);
assert.ok(D.atRateLimit(impatient.rate));

// Dropping the last answer returns to the same question.
const {schedule, answers} = visit(discounter(20));
const before = T.question(schedule, answers.slice(0, 7));
assert.deepEqual(T.question(schedule, [...answers.slice(0, 7), 'later'].slice(0, -1)), before);

// Model rates: one number, one rate per option order, or none.
const model = (first, second, extra = {}) => ({metrics: {
    diagnostics: {bidirectional: {mean_absolute_difference_share: 0.3, positional_bias_detected: extra.detected || false}},
    discount_estimates: T.DELAYS.map(({days}) => {
        const [a, b] = [first, second].map(rate => rate === null ? 0 : 100 / (1 + rate / 100) ** (days / 365));
        return {front_end_delay_days: 0, larger_amount: 100, delay_days: days, indifference_amount: (a + b) / 2, indifference_amount_sooner_first: a, indifference_amount_later_first: b};
    }),
}});
const steady = T.modelRate(model(10, 10));
assert.equal(Math.round(steady.rate), 10);
assert.equal(steady.orderDependent, false);
const torn = T.modelRate(model(10, 200, {detected: true}));
assert.deepEqual([Math.round(torn.low), Math.round(torn.high), torn.orderDependent], [10, 200, true]);
assert.equal(T.modelRate(model(null, null)).rate, null);
assert.equal(T.modelRate({}).rate, null);

const visitor = {low: 40, high: 60};
assert.equal(T.compare(visitor, steady), 'more');
assert.equal(T.compare(visitor, torn), 'depends');
assert.equal(T.compare({low: 2, high: 4}, torn), 'less');
assert.equal(T.compare({low: 8, high: 12}, steady), 'similar');
assert.equal(T.compare(visitor, T.modelRate({})), 'none');

// Every published full result can be compared or is left out on purpose.
const catalog = JSON.parse(fs.readFileSync(path.join(web, 'catalog.json'), 'utf8'));
for (const entry of catalog.models.filter(({files}) => files.time)) {
    const data = JSON.parse(fs.readFileSync(path.join(web, 'data', entry.files.time), 'utf8'));
    if (!data.benchmark_version) continue;
    const found = T.modelRate(data);
    if (D.zeroRewardChoices(data).unreliable) assert.equal(found.rate, null, entry.id);
    else assert.ok(found.low <= found.rate && found.rate <= found.high, entry.id);
}
console.log('Visitor task checks passed.');
