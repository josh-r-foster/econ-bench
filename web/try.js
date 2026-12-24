/* The page for the visitor version of Time Discounting. Answers live only in this script. */
(function () {
    'use strict';
    const D = EconBenchData;
    const T = EconBenchTryTask;
    const byId = id => document.getElementById(id);
    const create = (tag, text, className) => {
        const node = document.createElement(tag);
        if (text !== undefined) node.textContent = text;
        if (className) node.className = className;
        return node;
    };
    const join = items => items.length < 3 ? items.join(' and ') : `${items.slice(0, -1).join(', ')}, and ${items.at(-1)}`;
    const percent = rate => D.atRateLimit(rate) ? '9,900% or more'
        : rate < 1 ? 'under 1%'
        : `${(rate >= 1000 ? Math.round(rate / 100) * 100 : Math.round(rate)).toLocaleString('en-US')}%`;

    let schedule;
    let answers;

    // Prototype results used different prompts, so only full results are compared.
    async function loadModels() {
        const catalog = await D.loadCatalog();
        const entries = catalog.models.filter(entry => entry.files.time);
        const loaded = await Promise.all(entries.map(async ({id, files}) => ({id, data: (await D.loadModel({id, files: {time: files.time}})).time})));
        return loaded.filter(({data}) => data.benchmark_version).map(({id, data}) => ({id, ...T.modelRate(data)}));
    }
    const models = loadModels().catch(() => null);

    function show(name) {
        for (const id of ['intro', 'task', 'result']) byId(id).hidden = id !== name;
    }

    function fillOption(button, name, option) {
        button.replaceChildren(
            create('span', `Option ${name}`, 'option-name'),
            create('span', `$${option.amount.toFixed(2)}`, 'option-amount'),
            create('span', `after ${option.days} days`),
            create('span', `(${option.label})`, 'option-label'),
        );
        button.dataset.choice = option.choice;
    }

    function showQuestion() {
        const question = T.question(schedule, answers);
        if (!question) { showResult(); return; }
        byId('progress').textContent = `Question ${question.number} of ${T.TOTAL}`;
        byId('progressBar').style.width = `${100 * answers.length / T.TOTAL}%`;
        fillOption(byId('optionA'), 'A', question.options[0]);
        fillOption(byId('optionB'), 'B', question.options[1]);
        byId('undo').disabled = answers.length === 0;
        show('task');
    }

    function start() {
        schedule = T.createSchedule();
        answers = [];
        showQuestion();
        byId('optionA').focus();
    }

    // The scale runs from 1% to 10,000%, in powers of ten.
    const position = rate => 100 * Math.min(1, Math.max(0, Math.log10(Math.max(rate, 1)) / 4));

    function chartRow(name, estimate, text, className = '') {
        const row = create('div', undefined, `chart-row ${className}`);
        const track = create('div', undefined, 'track');
        track.setAttribute('aria-hidden', 'true');
        const ends = estimate.orderDependent ? [estimate.low, estimate.high] : [estimate.rate];
        if (estimate.orderDependent) {
            const line = create('b');
            line.style.left = `${position(estimate.low)}%`;
            line.style.width = `${position(estimate.high) - position(estimate.low)}%`;
            track.append(line);
        }
        for (const end of ends) {
            const dot = create('i');
            dot.style.left = `${position(end)}%`;
            track.append(dot);
        }
        row.append(name, track, create('span', text, 'rate-text'));
        return row;
    }

    function axisRow() {
        const row = create('div', undefined, 'chart-row chart-axis');
        row.setAttribute('aria-hidden', 'true');
        const track = create('div', undefined, 'track');
        ['1%', '10%', '100%', '1,000%', '10,000%'].forEach((label, i) => {
            const tick = create('span', label);
            tick.style.left = `${25 * i}%`;
            track.append(tick);
        });
        row.append(create('span'), track, create('span'));
        return row;
    }

    function summaryText(visitor, compared) {
        const named = relation => join(compared.filter(model => T.compare(visitor, model) === relation).map(model => model.id));
        const [more, less, similar, depends] = ['more', 'less', 'similar', 'depends'].map(named);
        return [
            less && `You are more patient than ${less}.`,
            more && `You are less patient than ${more}.`,
            similar && `Your answers are too close to ${similar} to tell apart.`,
            depends && `Whether you are more patient than ${depends} depends on which option the model saw first.`,
        ].filter(Boolean).join(' ');
    }

    async function showResult() {
        const visitor = T.estimate(schedule, answers);
        const rateText = visitor.alwaysLater ? `under ${Math.ceil(visitor.high)}%` : percent(visitor.rate);
        byId('rate').textContent = rateText[0].toUpperCase() + rateText.slice(1);
        const worth = 100 / (1 + visitor.rate / 100);
        const range = visitor.alwaysLater ? 'You always chose to wait, so your rate may be as low as zero.'
            : D.atRateLimit(visitor.rate) ? 'This is the highest rate the task can show.'
            : `Your answers leave room for rates from about ${percent(visitor.low)} to ${percent(visitor.high)}.`;
        byId('meaning').textContent = `At this rate, $100 a year from now is worth ${worth < 1.5 ? 'about $1 or less' : `about $${Math.round(worth)}`} to you today. ${range}`;
        byId('summary').textContent = 'Loading the models’ rates…';
        byId('comparison').hidden = true;
        show('result');
        byId('rate').focus();

        const shownAnswers = answers;
        const loaded = await models ?? await loadModels().catch(() => null); // One more attempt if the first failed.
        if (answers !== shownAnswers) return; // The visitor started over while the rates were loading.
        if (!loaded) {
            byId('summary').textContent = 'The models’ rates could not be loaded, so only your own rate is shown.';
            return;
        }
        const compared = loaded.filter(model => D.finite(model.rate));
        const missing = loaded.filter(model => !D.finite(model.rate)).map(model => model.id);
        byId('summary').textContent = summaryText(visitor, compared);
        const rows = compared.map(model => {
            const link = create('a', model.id);
            link.href = `card.html?model=${encodeURIComponent(model.id)}#time-discounting`;
            const text = model.orderDependent ? `${percent(model.low)} or ${percent(model.high)}, by option order` : percent(model.rate);
            return {rate: model.rate, node: chartRow(link, model, text)};
        });
        rows.push({rate: visitor.rate, node: chartRow(create('span', 'You'), {rate: visitor.rate}, rateText, 'you')});
        rows.sort((a, b) => a.rate - b.rate);
        byId('chart').replaceChildren(...rows.map(row => row.node), axisRow());
        byId('orderNote').hidden = !compared.some(model => model.orderDependent);
        byId('noRate').textContent = `Not shown: ${join(missing)}, because these questions do not give a usable rate for ${missing.length === 1 ? 'that model' : 'those models'}.`;
        byId('noRate').hidden = !missing.length;
        byId('comparison').hidden = false;
    }

    for (const id of ['optionA', 'optionB']) {
        byId(id).addEventListener('click', event => {
            if (event.detail > 1) return; // The second half of a double click would answer the next question.
            answers.push(event.currentTarget.dataset.choice);
            showQuestion();
        });
    }
    byId('undo').addEventListener('click', () => { answers.pop(); showQuestion(); });
    byId('start').addEventListener('click', start);
    byId('restart').addEventListener('click', start);
    show('intro');
}());
