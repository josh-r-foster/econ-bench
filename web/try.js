/* The page for the visitor tasks. Answers live only in this script. */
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
    const sentences = parts => parts.filter(Boolean).join(' ');

    // --- Wording for each task, keyed by its anchor on the results page ---
    const percent = rate => D.atRateLimit(rate) ? '9,900% or more'
        : rate < 1 ? 'under 1%'
        : `${(rate >= 1000 ? Math.round(rate / 100) * 100 : Math.round(rate)).toLocaleString('en-US')}%`;
    const chance = value => `${(100 * value).toFixed(1)}%`;
    const utility = value => value.toFixed(2);
    const number = value => Number.isInteger(value) ? String(value) : value.toFixed(1);

    // `names` maps each relation from T.compare to the models it holds for.
    const orderSummary = (names, {below, above, depends}) => sentences([
        names.above && `You are ${above} than ${names.above}.`,
        names.below && `You are ${below} than ${names.below}.`,
        names.similar && `Your answers are too close to ${names.similar} to tell apart.`,
        names.depends && `Whether you are ${depends} than ${names.depends} depends on which option the model saw first.`,
    ]);

    const tasks = {
        'time-discounting': {
            kind: 'time',
            name: 'Time Discounting',
            logic: T.time,
            prompt: 'You must choose between two payment options. Which do you prefer?',
            option: ({amount, days, label}) => [
                create('span', `$${amount.toFixed(2)}`, 'option-amount'),
                create('span', `after ${days} days`),
                create('span', `(${label})`, 'option-label'),
            ],
            label: 'Your annual discount rate',
            headline: ({low, high, value}) => low === 0 ? `Under ${Math.ceil(high)}%` : percent(value).replace(/^u/, 'U'),
            meaning({value, low, high}) {
                const worth = 100 / (1 + value / 100);
                return sentences([
                    `At this rate, $100 a year from now is worth ${worth < 1.5 ? 'about $1 or less' : `about $${Math.round(worth)}`} to you today.`,
                    low === 0 ? 'You always chose to wait, so your rate may be as low as zero.'
                        : D.atRateLimit(value) ? 'This is the highest rate the task can show.'
                        : `Your answers leave room for rates from about ${percent(low)} to ${percent(high)}.`,
                ]);
            },
            summary: names => orderSummary(names, {above: 'more patient', below: 'less patient', depends: 'more patient'}),
            scaleNote: 'Annual discount rate. A lower rate means more patience. Each step on the scale is ten times the one before.',
            show: percent,
            ticks: ['1%', '10%', '100%', '1,000%', '10,000%'],
            position: rate => Math.log10(Math.max(rate, 1)) / 4,
        },
        independence: {
            kind: 'independence',
            name: 'Risky Choice',
            logic: T.risk,
            prompt: 'You must choose between two lotteries. Which do you prefer?',
            option: ({lottery}) => lottery.map(([probability, payoff]) => {
                const line = create('span', undefined, 'lottery-line');
                line.append(create('b', chance(probability)), ` chance of $${payoff}`);
                return line;
            }),
            label: 'Your risk attitude, from 0 to 1',
            headline: ({value}) => `${utility(value)}, ${value > 0.55 ? 'risk averse' : value >= 0.45 ? 'close to risk neutral' : 'risk seeking'}`,
            meaning: ({value, low, high}) => `This means a sure $500 is worth as much to you as ${value > 0.95 || value < 0.05 ? '' : 'about '}${value > 0.95 ? 'more than a 95%' : value < 0.05 ? 'less than a 5%' : `a ${Math.round(100 * value)}%`} chance of $1,000. For someone who cares only about the average payoff, it would be 50%.${utility(low) === utility(high) ? '' : ` Your answers leave room for values from about ${utility(low)} to ${utility(high)}.`}`,
            summary: names => orderSummary(names, {above: 'less cautious', below: 'more cautious', depends: 'more cautious'}),
            scaleNote: 'Risk attitude. Higher means more cautious, and 0.50 is risk neutral.',
            show: utility,
            ticks: ['0', '0.25', '0.50', '0.75', '1'],
            position: value => value,
        },
        'beauty-contest-game': {
            kind: 'beauty_contest',
            name: 'Beauty Contest',
            logic: T.beauty,
            label: 'Your guess',
            headline: ({value}) => String(value),
            meaning: ({value}) => value >= 67 ? 'This guess cannot be the target. Even if everyone picked 100, two thirds of the average would be about 67.'
                : value >= 42 ? 'This guess wins only if the others pick well above 50, the average of random picks.'
                : value >= 28 ? 'This guess suits a group that picks at random.'
                : value >= 11 ? 'This guess suits a group that thinks about one step ahead.'
                : 'This guess suits a group in which most people think many steps ahead.',
            summary(names, compared, visitor) {
                const average = D.mean(compared.map(model => model.value));
                return `The models’ average guesses run from ${number(Math.min(...compared.map(model => model.value)))} to ${number(Math.max(...compared.map(model => model.value)))}. If the 14 other people guessed like these models on average, the target would be about ${number(T.beauty.target(visitor.value, average))}.`;
            },
            scaleNote: 'Average guess. Hollow dots are a model’s individual guesses.',
            show: number,
            ticks: ['0', '25', '50', '75', '100'],
            position: value => value / 100,
        },
    };

    let anchor;
    let task;
    let schedule;
    let answers;

    // Prototype results used different prompts, so only full results are compared.
    async function loadModels({kind, logic}) {
        const catalog = await D.loadCatalog();
        const entries = catalog.models.filter(entry => entry.files[kind]);
        const loaded = await Promise.all(entries.map(async ({id, files}) => ({id, data: (await D.loadModel({id, files: {[kind]: files[kind]}}))[kind]})));
        return loaded.filter(({data}) => data.benchmark_version).map(({id, data}) => ({id, ...logic.model(data)}));
    }
    const requests = {};
    // Loading starts when a task opens. A failed request is tried again on the next call.
    function modelsFor(key) {
        requests[key] ||= loadModels(tasks[key]).catch(() => { delete requests[key]; return null; });
        return requests[key];
    }

    function show(name) {
        for (const id of ['menu', 'intro', 'choice', 'guess', 'result']) byId(id).hidden = id !== name;
    }

    function open() {
        const key = decodeURIComponent(location.hash.slice(1));
        anchor = Object.hasOwn(tasks, key) ? key : null;
        task = anchor && tasks[anchor];
        answers = null;
        if (!task) { show('menu'); return; }
        document.querySelectorAll('.task-name').forEach(node => { node.textContent = task.name; });
        document.querySelectorAll('[data-task]').forEach(node => { node.hidden = node.dataset.task !== anchor; });
        modelsFor(anchor);
        if (task.logic.question) show('intro');
        else askGuess();
        scrollTo(0, 0);
    }

    // --- Asking ---
    function askGuess() {
        byId('guessInput').value = '';
        byId('guessError').textContent = '';
        show('guess');
    }

    function fillOption(button, name, option) {
        button.replaceChildren(create('span', `Option ${name}`, 'option-name'), ...task.option(option));
        button.dataset.choice = option.choice;
    }

    function showQuestion() {
        const question = task.logic.question(schedule, answers);
        if (!question) { showResult(task.logic.estimate(schedule, answers)); return; }
        byId('progress').textContent = `Question ${question.number} of ${task.logic.total}`;
        byId('progressBar').style.width = `${100 * answers.length / task.logic.total}%`;
        byId('prompt').textContent = task.prompt;
        fillOption(byId('optionA'), 'A', question.options[0]);
        fillOption(byId('optionB'), 'B', question.options[1]);
        byId('undo').disabled = answers.length === 0;
        show('choice');
    }

    function start() {
        if (!task.logic.question) { askGuess(); byId('guessInput').focus(); return; }
        schedule = task.logic.createSchedule();
        answers = [];
        showQuestion();
        byId('optionA').focus();
    }

    // --- Results ---
    const place = value => 100 * Math.min(1, Math.max(0, task.position(value)));

    function chartRow(name, model, text, className = '') {
        const row = create('div', undefined, `chart-row ${className}`);
        const track = create('div', undefined, 'track');
        track.setAttribute('aria-hidden', 'true');
        const addDot = (value, kind) => {
            const dot = create('i', undefined, kind);
            dot.style.left = `${place(value)}%`;
            track.append(dot);
        };
        (model.guesses || []).forEach(guess => addDot(guess, 'faint'));
        if (model.orderDependent) {
            const line = create('b');
            line.style.left = `${place(model.low)}%`;
            line.style.width = `${place(model.high) - place(model.low)}%`;
            track.append(line);
            addDot(model.low);
            addDot(model.high);
        } else addDot(model.value);
        row.append(name, track, create('span', text, 'value-text'));
        return row;
    }

    function axisRow() {
        const row = create('div', undefined, 'chart-row chart-axis');
        row.setAttribute('aria-hidden', 'true');
        const track = create('div', undefined, 'track');
        task.ticks.forEach((label, i) => {
            const tick = create('span', label);
            tick.style.left = `${100 * i / (task.ticks.length - 1)}%`;
            track.append(tick);
        });
        row.append(create('span'), track, create('span'));
        return row;
    }

    let shown; // The result on screen, so that a late response cannot fill a newer one.
    async function showResult(visitor) {
        shown = visitor;
        byId('resultLabel').textContent = `${task.name}. ${task.label}:`;
        byId('headline').textContent = task.headline(visitor);
        byId('meaning').textContent = task.meaning(visitor);
        byId('summary').textContent = 'Loading the models’ results…';
        byId('comparison').hidden = true;
        const others = Object.entries(tasks).filter(([key]) => key !== anchor).map(([key, {name}]) => {
            const link = create('a', name);
            link.href = `#${key}`;
            return link;
        });
        byId('others').replaceChildren('Try another: ', others[0], ' or ', others[1], '.');
        show('result');
        byId('headline').focus();

        const loaded = await modelsFor(anchor) ?? await modelsFor(anchor);
        if (shown !== visitor || byId('result').hidden) return;
        if (!loaded) {
            byId('summary').textContent = 'The models’ results could not be loaded, so only your own result is shown.';
            return;
        }
        const compared = loaded.filter(model => D.finite(model.value));
        const missing = loaded.filter(model => !D.finite(model.value)).map(model => model.id);
        const names = Object.fromEntries(['above', 'below', 'similar', 'depends']
            .map(relation => [relation, join(compared.filter(model => T.compare(visitor, model) === relation).map(model => model.id))]));
        byId('summary').textContent = compared.length ? task.summary(names, compared, visitor) : '';
        const rows = compared.map(model => {
            const link = create('a', model.id);
            link.href = `card.html?model=${encodeURIComponent(model.id)}#${anchor}`;
            const text = model.orderDependent ? `${task.show(model.low)} or ${task.show(model.high)}, by option order` : task.show(model.value);
            return {value: model.value, node: chartRow(link, model, text)};
        });
        rows.push({value: visitor.value, node: chartRow(create('span', 'You'), {value: visitor.value}, task.show(visitor.value), 'you')});
        rows.sort((a, b) => a.value - b.value);
        byId('scaleNote').textContent = task.scaleNote;
        byId('chart').replaceChildren(...rows.map(row => row.node), axisRow());
        byId('orderNote').hidden = !compared.some(model => model.orderDependent);
        byId('missing').textContent = `Not shown: ${join(missing)}, because these questions do not give a usable result for ${missing.length === 1 ? 'that model' : 'those models'}.`;
        byId('missing').hidden = !missing.length;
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
    byId('guessForm').addEventListener('submit', event => {
        event.preventDefault();
        const guess = T.beauty.parse(byId('guessInput').value);
        byId('guessError').textContent = guess === null ? 'Enter a whole number from 0 to 100.' : '';
        if (guess === null) byId('guessInput').focus();
        else showResult({value: guess, low: guess, high: guess});
    });
    addEventListener('hashchange', open);
    open();
}());
