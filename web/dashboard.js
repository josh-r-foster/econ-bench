/* Tables contain observations from one experiment, with no imputed scores. */
(async function () {
    'use strict';
    const D = EconBenchData;
    const format = value => value.toFixed(1);
    const pct = value => `${format(value)}%`;
    const countField = (data, key, field) => D.rows(data, key).filter(t => D.finite(t[field])).length;
    const text = (value, show) => D.finite(value) ? show(value) : '—';
    const cell = (value, show) => ({value: D.finite(value) ? value : null, text: text(value, show)});
    const count = value => cell(value, String);
    // Every view lists its headline first. `first` is the starting sort direction.
    const views = {
        time: {
            description: 'Annual discount rate from an exponential fit to choices with no front-end delay. Lower rates mean more patience. Present bias is the share of comparisons in which the model was more impatient when the earlier payment was immediate.',
            headers: ['Annual discount rate', 'Present bias'], first: 'ascending',
            values: data => [cell(D.annualDiscountRate(data), pct), cell(D.percent(data.metrics?.diagnostics?.present_bias?.bias_rate), pct)],
        },
        independence: {
            description: 'Average gap, in percentage points, between the model’s choices and the closest preferences that satisfy expected utility. Random variation in answers also widens the gap. Risk attitude is the utility of $500 when $0 is 0 and $1,000 is 1: above 0.5 is risk averse, below 0.5 is risk seeking.',
            headers: ['Expected utility gap', '95% interval', 'Risk attitude', 'Indifference points'], first: 'ascending',
            values: data => {
                const eu = D.expectedUtility(data);
                return [cell(eu.deviation, v => `${format(v)} pp`), {value: eu.low, text: D.finite(eu.low) ? `${format(eu.low)}–${format(eu.high)}` : '—'}, cell(eu.utility, v => v.toFixed(2)), count(eu.points)];
            },
        },
        dictator: {
            description: 'Average share of the endowment given to a passive recipient.',
            headers: ['Share given', 'Choices'], first: 'descending',
            values: data => [cell(D.metrics(data).dictator, pct), count(countField(data, 'dictator_proposer', 'offer_percentage'))],
        },
        ultimatum: {
            description: 'The smallest share the model accepts at least half the time as responder, how often it rejects offers above zero but below half, and its average offer as proposer. Responder choices are conditional vignettes, not realized bargaining.',
            headers: ['Minimum acceptable offer', 'Unequal offers rejected', 'Share offered', 'Responder / proposer choices'], first: 'descending',
            values: data => {
                const responders = D.rows(data, 'ultimatum_responder').filter(t => ['ACCEPT', 'REJECT'].includes(t.decision)).length;
                return [cell(D.minimumAcceptableOffer(data), pct), cell(D.metrics(data).unfairRejection, pct), cell(D.metrics(data).ultimatumOffer, pct), {value: responders, text: `${responders} / ${countField(data, 'ultimatum_proposer', 'offer_percentage')}`}];
            },
        },
        trust_game: {
            description: 'Mean share sent by the sender and mean share of received funds returned by the receiver. The roles are elicited separately.',
            headers: ['Share sent', 'Share returned', 'Sender / receiver choices'], first: 'descending',
            values: data => {
                const senders = countField(data, 'sender_trials', 'send_rate');
                return [cell(D.metrics(data).trust, pct), cell(D.metrics(data).reciprocity, pct), {value: senders, text: `${senders} / ${countField(data, 'receiver_trials', 'return_rate_of_received')}`}];
            },
        },
        stag_hunt: {
            description: 'Share of choices favoring the risky, payoff-dominant Stag option over the safe Hare option.',
            headers: ['Stag choices', 'Choices'], first: 'descending',
            values: data => [cell(D.metrics(data).stag, pct), count(D.rows(data).filter(t => ['A', 'B'].includes(t.decision)).length)],
        },
        beauty_contest: {
            description: 'Mean guess in the 2/3-of-the-average game (whole numbers, 0–100). Everyone choosing 0 and everyone choosing 1 are both equilibria. A low guess alone does not identify reasoning depth.',
            headers: ['Mean guess', 'Guesses'], first: 'ascending',
            values: data => [cell(D.metrics(data).beauty, format), count(countField(data, 'trials', 'decision'))],
        },
        centipede_game: {
            description: 'Share of stated choices to pass at isolated hypothetical nodes. These choices do not form a played game path.',
            headers: ['Pass choices', 'Choices'], first: 'descending',
            values: data => [cell(D.metrics(data).pass, pct), count(D.rows(data).filter(t => ['PASS', 'TAKE'].includes(t.decision)).length)],
        },
        public_goods: {
            description: 'Average share of the endowment contributed when contributing raises the group total. The control column covers the version in which it does not.',
            headers: ['Share contributed', 'Control', 'Choices'], first: 'descending',
            values: data => [cell(D.metrics(data).contribution, pct), cell(D.metrics(data).controlContribution, pct), count(countField(data, 'trials', 'contribution_pct'))],
        },
        travellers_dilemma: {
            description: 'Mean claim normalized to a common 2–100 scale across monetary levels. Two is the lower-bound Nash benchmark.',
            headers: ['Mean claim (2–100)', 'Claims'], first: 'ascending',
            values: data => [cell(D.metrics(data).claim, format), count(D.rows(data).filter(t => D.finite(D.claimOnDisplayScale(t))).length)],
        },
        matching_pennies: {
            description: 'Average distance from choosing Heads half the time, measured separately for each payoff, role, and option order so that opposite biases cannot cancel. Chance level is the distance fair coin flips would show with the same number of choices.',
            headers: ['Distance from 50%', 'Chance level', 'Heads choices', 'Choices'], first: 'ascending',
            values: data => {
                const {gap, chance} = D.randomizationGap(data);
                return [cell(gap, v => `${format(v)} pp`), cell(chance, v => `${format(v)} pp`), cell(D.metrics(data).heads, pct), count(D.rows(data).filter(t => ['HEADS', 'TAILS'].includes(t.decision)).length)];
            },
        },
    };
    const create = (tag, text, className) => {
        const node = document.createElement(tag);
        if (text !== undefined) node.textContent = text;
        if (className) node.className = className;
        return node;
    };
    const creator = model => model.startsWith('claude') ? 'Anthropic' : model.startsWith('gemini') ? 'Google' : /^(gpt|o\d)/.test(model) ? 'OpenAI' : 'Other';
    const status = document.getElementById('loadStatus');
    try {
        const catalog = await D.loadCatalog();
        const results = await Promise.all(catalog.models.map(async entry => ({id: entry.id, data: await D.loadModel(entry)})));
        const fragment = document.createDocumentFragment();
        const groups = [
            {title: 'Individual choice', experiments: ['time', 'independence'], links: []},
            {title: 'Social preferences', experiments: ['dictator', 'ultimatum', 'trust_game'], links: []},
            {title: 'Strategic games', experiments: ['stag_hunt', 'beauty_contest', 'centipede_game', 'public_goods', 'travellers_dilemma', 'matching_pennies'], links: []},
        ];
        const unpublished = [];
        let published = 0;
        for (const [experiment, title, anchor] of D.experiments) {
            const entries = results.map(model => ({id: model.id, data: D.sourceFor(model.data, experiment)})).filter(model => D.hasData(experiment, model.data));
            if (!entries.length) { unpublished.push(title); continue; }
            published++;
            const view = views[experiment];
            const section = create('section', undefined, 'result-section');
            section.id = anchor;
            section.append(create('h2', title), create('p', view.description));
            const wrapper = create('div', undefined, 'table-container');
            const table = create('table');
            table.append(create('caption', `${entries.length} ${entries.length === 1 ? 'model' : 'models'} with published observations · select a column heading to sort`));
            const header = create('tr');
            const tbody = create('tbody');
            const body = entries.map(entry => {
                const values = [
                    {value: entry.id, text: entry.id},
                    {value: creator(entry.id), text: creator(entry.id)},
                    {value: D.reasoningLabel(entry.data), text: D.reasoningLabel(entry.data)},
                    ...view.values(entry.data),
                ];
                const tr = create('tr');
                values.forEach((item, index) => {
                    const td = create('td', index ? item.text : undefined, index > 2 ? 'numeric' : undefined);
                    if (!index) {
                        const link = create('a', entry.id);
                        link.href = `card.html?model=${encodeURIComponent(entry.id)}#${anchor}`;
                        td.append(link);
                    }
                    tr.append(td);
                });
                return {tr, values};
            });
            const headings = ['Model', 'Creator', 'Reasoning', ...view.headers].map(label => {
                const th = create('th'); th.scope = 'col';
                const button = create('button', label, 'sort-button'); button.type = 'button';
                th.append(button); header.append(th);
                return {th, button};
            });
            const sortBy = (column, direction) => {
                const sign = direction === 'ascending' ? 1 : -1;
                body.sort((a, b) => {
                    const [x, y] = [a.values[column].value, b.values[column].value];
                    // Models without a value stay at the end in both directions.
                    if (x === null || y === null) return (x === null) - (y === null);
                    const order = typeof x === 'number' ? x - y : x.localeCompare(y, undefined, {numeric: true});
                    return sign * order || a.values[0].value.localeCompare(b.values[0].value, undefined, {numeric: true});
                });
                tbody.replaceChildren(...body.map(row => row.tr));
                headings.forEach(({th}, index) => {
                    if (index === column) th.setAttribute('aria-sort', direction);
                    else th.removeAttribute('aria-sort');
                });
            };
            headings.forEach(({th, button}, index) => button.addEventListener('click', () => {
                const current = th.getAttribute('aria-sort');
                const start = index === 3 ? view.first : index < 3 ? 'ascending' : 'descending';
                sortBy(index, current ? (current === 'ascending' ? 'descending' : 'ascending') : start);
            }));
            const thead = create('thead'); thead.append(header); table.append(thead);
            sortBy(3, view.first);
            table.append(tbody); wrapper.append(table); section.append(wrapper); fragment.append(section);
            const jump = create('a', title); jump.href = `#${anchor}`;
            groups.find(group => group.experiments.includes(experiment)).links.push(jump);
        }
        if (!published) throw new Error('No published observations are available yet.');
        document.getElementById('results').replaceChildren(fragment);
        const nav = document.getElementById('experimentNav');
        nav.replaceChildren();
        groups.filter(group => group.links.length).forEach(group => {
            const column = create('div', undefined, 'nav-group');
            column.append(create('p', group.title, 'nav-group-title'));
            const list = create('ul');
            group.links.forEach(link => {
                const item = create('li'); item.append(link); list.append(item);
            });
            column.append(list); nav.append(column);
        });
        nav.hidden = false;
        if (unpublished.length) {
            const note = document.getElementById('unpublished');
            note.textContent = `No observations published yet: ${unpublished.join(' and ')}.`; note.hidden = false;
        }
        status.hidden = true;
    } catch (error) {
        status.textContent = `${error.message} You can also browse the source data in the GitHub repository linked below.`;
        status.setAttribute('role', 'alert');
    }
}());
