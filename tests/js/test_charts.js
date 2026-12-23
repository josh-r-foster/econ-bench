'use strict';
// Runs the chart builders in card.html with a recording Chart and checks the plotted values.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const D = require('../../web/data.js');
const card = fs.readFileSync(path.resolve(__dirname, '../../web/card.html'), 'utf8');
const between = (start, end) => card.slice(card.indexOf(start), card.indexOf(end, card.indexOf(start)));
const code = `${between('let econChart =', 'const D = EconBenchData')}\n${between('function renderTimeChart', '// --- Initialization')}`;
function chart(renderer, canvas, data) {
    const drawn = {};
    class Chart { constructor(id, config) { drawn[id] = config.data; } destroy() {} }
    const document = {getElementById: id => ({getContext: () => id})};
    vm.runInNewContext(`${code}\n${renderer}(data)`, {D, Chart, document, window: {}, data});
    // Values cross from the other context as plain JSON.
    return JSON.parse(JSON.stringify(drawn[canvas]));
}
const choices = (count, passes, fields) => Array.from({length: count}, (_, i) => ({...fields, decision: i < passes ? 'PASS' : 'TAKE'}));

// Canonical metrics have no by-level table. A missing cell stays empty instead of becoming zero.
const centipede = chart('renderCentipedeChart', 'centipedeChart', {metrics: {overall_pass_rate: 0.5}, trials: [
    ...choices(10, 0, {monetary_level: 10, current_turn: 1}), ...choices(10, 3, {monetary_level: 10, current_turn: 3}),
    ...choices(10, 10, {monetary_level: 1000, current_turn: 1})]});
assert.deepEqual(centipede.datasets.map(d => [d.label, d.data]), [['> PASS_RATE_$10', [0, 30]], ['> PASS_RATE_$1k', [100, null]]]);
const prototype = chart('renderCentipedeChart', 'centipedeChart', {trials: choices(1, 0, {magnitude: 1, current_turn: 1})});
assert.equal(prototype.datasets[0].label, '> PASS_RATE_$10');

const goods = chart('renderPublicGoodsChart', 'publicGoodsChart', {trials: [
    {endowment: 10, multiplier: 1.25, contribution_pct: 0.2}, {endowment: 10, multiplier: 1.25, contribution_pct: 0.4},
    {endowment: 100, multiplier: 2, contribution_pct: 0}]});
assert.deepEqual(goods.datasets.map(d => [d.label, d.data.map(v => v === null ? null : Math.round(v))]),
    [['> MULTIPLIER_1.25x', [30, null]], ['> MULTIPLIER_2x', [null, 0]]]);

const offers = [{pool_amount: 100, offer_percentage: 40}];
assert.deepEqual(chart('renderAltruismChart', 'altruismChart', {dictator_proposer: offers}).datasets[0].data, [null, 40, null]);
assert.deepEqual(chart('renderFairnessProposerChart', 'fairnessProposerChart', {ultimatum_proposer: offers}).datasets[0].data, [null, 40, null]);
console.log('Chart value checks passed.');
