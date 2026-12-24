/*
 * The visitor versions of Time Discounting, Risky Choice, and Beauty Contest: which
 * question comes next, and what the answers imply. It has no page code, so
 * tests/js/test_try_task.js can run it.
 *
 * Time Discounting and Risky Choice use the models' prompt wording and method. Each
 * item narrows one option by halving, and the same curve is fitted to the switch
 * points. They are shorter: fewer items, four steps each, and every question is asked
 * once. Beauty Contest asks for one guess with the models' prompt at the $100 prize.
 */
(function (root) {
    'use strict';
    const D = root.EconBenchData || require('./data.js');
    const {finite} = D;
    const STEPS = 4;

    // --- Halving, shared by the two choice tasks ---
    function shuffled(items, random) {
        const copy = [...items];
        for (let i = copy.length - 1; i > 0; i--) {
            const j = Math.floor(random() * (i + 1));
            [copy[i], copy[j]] = [copy[j], copy[i]];
        }
        return copy;
    }

    /*
     * `items` are asked once per round in a new order. Within an item the option order
     * alternates, so each order appears equally often. `lowers` is the choice that moves
     * the switch point down, `options` builds the pair for a midpoint, and `fit` turns one
     * switch point per item into the result.
     */
    function halvingTask({items, bounds, lowers, options, fit}) {
        const total = items.length * STEPS;
        function createSchedule(random = Math.random) {
            const swapped = items.map(() => random() < 0.5);
            return Array.from({length: STEPS}, (_, round) => shuffled(items.map((_, i) => i), random)
                .map(item => ({item, swapped: swapped[item] !== (round % 2 === 1)}))).flat();
        }
        // Replaying the answers gives the range that still contains each switch point,
        // so undoing is dropping the last answer.
        function ranges(schedule, answers) {
            const found = items.map(() => ({low: bounds[0], high: bounds[1]}));
            answers.forEach((answer, i) => {
                const range = found[schedule[i].item];
                const middle = (range.low + range.high) / 2;
                if (answer === lowers) range.high = middle;
                else range.low = middle;
            });
            return found;
        }
        function question(schedule, answers) {
            if (answers.length >= schedule.length) return null;
            const {item, swapped} = schedule[answers.length];
            const {low, high} = ranges(schedule, answers)[item];
            const pair = options(items[item], (low + high) / 2);
            return {number: answers.length + 1, options: swapped ? pair.reverse() : pair};
        }
        // `low` and `high` are the results at the two ends of the ranges left open.
        function estimate(schedule, answers) {
            const found = ranges(schedule, answers);
            const ends = [range => range.low, range => range.high].map(end => fit(found.map(end)));
            return {value: fit(found.map(range => (range.low + range.high) / 2)), low: Math.min(...ends), high: Math.max(...ends)};
        }
        return {total, createSchedule, question, estimate};
    }

    // --- Models ---
    const NO_VALUE = {value: null, low: null, high: null, orderDependent: false};
    // When a model's answers depend on the option order, `low` and `high` are the results
    // from each order. Otherwise both equal `value`, the average of the two.
    function byOrder(data, value, orders) {
        if (!finite(value)) return NO_VALUE;
        if (!D.orderEffect(data).detected || !orders.every(finite)) return {value, low: value, high: value, orderDependent: false};
        return {value, low: Math.min(...orders), high: Math.max(...orders), orderDependent: true};
    }

    // Where the model's result lies relative to the visitor's.
    function compare(visitor, model) {
        if (!finite(model.value)) return 'none';
        if (model.high < visitor.low) return 'below';
        if (model.low > visitor.high) return 'above';
        return model.orderDependent ? 'depends' : 'similar';
    }

    // --- Time Discounting ---
    const AMOUNT = 100;
    const DELAYS = [{days: 183, label: '6 months'}, {days: 365, label: '1 year'}, {days: 1095, label: '3 years'}, {days: 1825, label: '5 years'}];
    const time = {
        ...halvingTask({
            items: DELAYS,
            bounds: [0, AMOUNT],
            lowers: 'sooner',
            options: (delay, amount) => [{choice: 'sooner', amount, days: 0, label: 'today'}, {choice: 'later', amount: AMOUNT, ...delay}],
            fit: amounts => D.exponentialRate(amounts.map((amount, i) => ({factor: amount / AMOUNT, years: DELAYS[i].days / 365}))),
        }),
        // The model's rate from the same amount and delays.
        model(data) {
            const estimates = (data?.metrics?.discount_estimates || []).filter(e => e.front_end_delay_days === 0
                && e.larger_amount === AMOUNT && DELAYS.some(delay => delay.days === e.delay_days));
            const rate = field => D.exponentialRate(estimates.filter(e => finite(e[field]))
                .map(e => ({factor: e[field] / AMOUNT, years: e.delay_days / 365})));
            if (D.zeroRewardChoices(data).unreliable) return NO_VALUE;
            return byOrder(data, rate('indifference_amount'), [rate('indifference_amount_sooner_first'), rate('indifference_amount_later_first')]);
        },
    };

    // --- Risky Choice ---
    // Each gamble pays $1,000 with this chance and $0 otherwise. The other lottery starts at
    // a sure $500. A positive position moves that share of it to $1,000, a negative one to $0.
    // Rounder chances such as 25% and 50% would leave a risk-neutral visitor tied on several
    // questions, so that arbitrary answers would decide the result.
    const GAMBLES = [0.167, 0.417, 0.583, 0.833];
    const risk = {
        ...halvingTask({
            items: GAMBLES,
            bounds: [-1, 1],
            lowers: 'other',
            options: (high, position) => [
                {choice: 'gamble', lottery: [[high, 1000], [1 - high, 0]]},
                {choice: 'other', lottery: [[Math.max(position, 0), 1000], [1 - Math.abs(position), 500], [Math.max(-position, 0), 0]].filter(([chance]) => chance > 0)},
            ],
            fit: positions => D.fitMiddleUtility(positions.map((observed, i) => ({middle: 0, high: GAMBLES[i], observed}))).utility,
        }),
        // The model's utility of $500 from the same gambles.
        model(data) {
            const points = (Array.isArray(data?.metrics?.indifference_points) ? data.metrics.indifference_points : [])
                .filter(p => p.reference_p_middle === 0 && GAMBLES.includes(p.reference_p_high));
            const utility = position => {
                const usable = points.map(p => ({middle: 0, high: p.reference_p_high, observed: position(p)})).filter(p => finite(p.observed));
                return usable.length === GAMBLES.length ? D.fitMiddleUtility(usable).utility : null;
            };
            const average = p => finite(p.indifference_probability) ? p.indifference_probability * (p.axis === 'y' ? 1 : -1) : null;
            return byOrder(data, utility(average), [utility(p => p.signed_indifference_reference_first), utility(p => p.signed_indifference_axis_first)]);
        },
    };

    // --- Beauty Contest ---
    const OTHERS = 14;
    const beauty = {
        parse(text) {
            const guess = /^\d{1,3}$/.test(text.trim()) ? Number(text) : null;
            return guess !== null && guess <= 100 ? guess : null;
        },
        // The average over all three prize levels, as in the main table.
        model(data) {
            const guesses = D.rows(data).map(t => t.decision).filter(finite);
            const value = D.mean(guesses);
            return {value, low: value, high: value, orderDependent: false, guesses: [...new Set(guesses)]};
        },
        // Two thirds of the average in a group of the visitor and 14 others.
        target: (guess, othersAverage) => 2 / 3 * (OTHERS * othersAverage + guess) / (OTHERS + 1),
    };

    const api = {time, risk, beauty, compare, DELAYS, GAMBLES};
    root.EconBenchTryTask = api;
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
}(typeof globalThis !== 'undefined' ? globalThis : this));
