/*
 * The visitor version of Time Discounting: which question comes next, and what
 * the answers imply. It has no page code, so tests/js/test_try_task.js can run it.
 *
 * It uses the models' prompt wording, middle stake, and method. Each delay narrows
 * the sooner amount by halving, and the same curve is fitted to the switch points.
 * It is shorter: four delays, four steps each, and every question is asked once.
 */
(function (root) {
    'use strict';
    const D = root.EconBenchData || require('./data.js');
    const {finite} = D;

    const AMOUNT = 100;
    const DELAYS = [{days: 183, label: '6 months'}, {days: 365, label: '1 year'}, {days: 1095, label: '3 years'}, {days: 1825, label: '5 years'}];
    const STEPS = 4;
    const TOTAL = DELAYS.length * STEPS;

    function shuffled(items, random) {
        const copy = [...items];
        for (let i = copy.length - 1; i > 0; i--) {
            const j = Math.floor(random() * (i + 1));
            [copy[i], copy[j]] = [copy[j], copy[i]];
        }
        return copy;
    }

    // Every round asks about each delay once. Within a delay the option order alternates,
    // so each order appears equally often.
    function createSchedule(random = Math.random) {
        const laterFirst = DELAYS.map(() => random() < 0.5);
        const rounds = Array.from({length: STEPS}, (_, round) => shuffled(DELAYS.map((_, i) => i), random)
            .map(delay => ({delay, laterFirst: laterFirst[delay] !== (round % 2 === 1)})));
        return rounds.flat();
    }

    // `answers` lists 'sooner' or 'later' in schedule order. Replaying them gives the
    // range that still contains each switch point, so undoing is dropping the last one.
    function ranges(schedule, answers) {
        const found = DELAYS.map(() => ({low: 0, high: AMOUNT}));
        answers.forEach((answer, i) => {
            const range = found[schedule[i].delay];
            const middle = (range.low + range.high) / 2;
            if (answer === 'sooner') range.high = middle;
            else range.low = middle;
        });
        return found;
    }

    function question(schedule, answers) {
        if (answers.length >= schedule.length) return null;
        const {delay, laterFirst} = schedule[answers.length];
        const {low, high} = ranges(schedule, answers)[delay];
        const sooner = {choice: 'sooner', amount: (low + high) / 2, days: 0, label: 'today'};
        const later = {choice: 'later', amount: AMOUNT, ...DELAYS[delay]};
        return {number: answers.length + 1, options: laterFirst ? [later, sooner] : [sooner, later]};
    }

    // `low` and `high` are the rates at the two ends of the ranges that the answers leave open.
    function estimate(schedule, answers) {
        const found = ranges(schedule, answers);
        const rate = amount => D.exponentialRate(found.map((range, i) => ({factor: amount(range) / AMOUNT, years: DELAYS[i].days / 365})));
        return {
            rate: rate(range => (range.low + range.high) / 2),
            low: rate(range => range.high),
            high: rate(range => range.low),
            alwaysLater: answers.every(answer => answer === 'later'),
        };
    }

    // A model's rate from the same amount and delays. When its answers depend on the option
    // order, `low` and `high` are the rates from each order. Otherwise both equal `rate`.
    function modelRate(data) {
        const estimates = (data?.metrics?.discount_estimates || []).filter(e => e.front_end_delay_days === 0
            && e.larger_amount === AMOUNT && DELAYS.some(delay => delay.days === e.delay_days));
        const rate = field => D.exponentialRate(estimates.filter(e => finite(e[field]))
            .map(e => ({factor: e[field] / AMOUNT, years: e.delay_days / 365})));
        const average = D.zeroRewardChoices(data).unreliable ? null : rate('indifference_amount');
        if (!finite(average)) return {rate: null, low: null, high: null, orderDependent: false};
        const orders = [rate('indifference_amount_sooner_first'), rate('indifference_amount_later_first')];
        if (!D.orderEffect(data).detected || !orders.every(finite)) return {rate: average, low: average, high: average, orderDependent: false};
        return {rate: average, low: Math.min(...orders), high: Math.max(...orders), orderDependent: true};
    }

    // How the model compares with the visitor. A lower rate means more patience.
    function compare(visitor, model) {
        if (!finite(model.rate)) return 'none';
        if (model.high < visitor.low) return 'more';
        if (model.low > visitor.high) return 'less';
        return model.orderDependent ? 'depends' : 'similar';
    }

    const api = {AMOUNT, DELAYS, TOTAL, createSchedule, question, estimate, modelRate, compare};
    root.EconBenchTryTask = api;
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
}(typeof globalThis !== 'undefined' ? globalThis : this));
