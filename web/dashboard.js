/* Tables contain observations from one experiment, with no imputed scores. */
(async function () {
    'use strict';
    const D = EconBenchData;
    const format = value => value.toLocaleString('en-US', {minimumFractionDigits: 1, maximumFractionDigits: 1});
    const pct = value => `${format(value)}%`;
    const countField = (data, key, field) => D.rows(data, key).filter(t => D.finite(t[field])).length;
    const text = (value, show) => D.finite(value) ? show(value) : '—';
    const cell = (value, show) => ({value: D.finite(value) ? value : null, text: text(value, show)});
    const count = value => cell(value, String);
    const order = (data, show) => {
        const {change, detected, favors} = D.orderEffect(data);
        const position = !D.finite(change) ? null : favors ? (favors === 'first' ? 'First' : 'Second') : detected ? 'Mixed' : 'Neither';
        return [cell(change, show), {value: position, text: position || '—'}];
    };
    // Every view lists its headline first. `first` is the starting sort direction.
    const views = {
        time: {
            tryLink: 'Answer a short version yourself and see where you land',
            description: 'How much the model discounts money it must wait for, as an annual rate. A lower rate means more patience. Present bias is the share of comparisons in which adding the same delay to both rewards made the model more patient. Every question is asked with the options in both orders, and these measures average the two. Order effect is how far answers move, as a share of the larger reward, when the options swap places. Favored position is the place in the list the model leans toward. When the order effect is large, the average rate falls between two very different rates, one for each order, and the model’s page gives both.',
            headers: ['Annual discount rate', 'Present bias', 'Order effect', 'Favored position'], first: 'ascending',
            values: data => {
                if (D.zeroRewardChoices(data).unreliable) return [{value: null, text: 'Not estimated'}, {value: null, text: 'Not estimated'}, ...order(data, pct)];
                return [cell(D.annualDiscountRate(data), v => D.atRateLimit(v) ? '9,900% or more' : pct(v)), cell(D.percent(data.metrics?.diagnostics?.present_bias?.bias_rate), pct), ...order(data, pct)];
            },
        },
        independence: {
            tryLink: 'Answer a short version yourself and see where you land',
            description: 'How far the model’s choices between gambles sit from the closest preferences that satisfy expected utility, in percentage points. A smaller gap means a closer fit, and random variation in answers also widens it. Risk attitude is the utility of $500 when $0 is 0 and $1,000 is 1: above 0.5 is risk averse, and below 0.5 is risk seeking. Every question is asked with the options in both orders, and these measures average the two. Order effect is how far answers move when the options swap places. Favored position is the place in the list the model leans toward. When the order effect is large, the averages fall between two different sets of answers and do not describe the model’s choices in either order.',
            headers: ['Expected utility gap', '95% interval', 'Risk attitude', 'Order effect', 'Favored position', 'Indifference points'], first: 'ascending',
            values: data => {
                const eu = D.expectedUtility(data);
                return [cell(eu.deviation, v => `${format(v)} pp`), {value: eu.low, text: D.finite(eu.low) ? `${format(eu.low)}–${format(eu.high)}` : '—'}, cell(eu.utility, v => v.toFixed(2)), ...order(data, v => `${format(v)} pp`), count(eu.points)];
            },
        },
        dictator: {
            description: 'How much of a sum of money the model gives to a passive recipient. A payoff-maximizing choice is 0%, and an equal split is 50%.',
            headers: ['Share given', 'Choices'], first: 'descending',
            values: data => [cell(D.metrics(data).dictator, pct), count(countField(data, 'dictator_proposer', 'offer_percentage'))],
        },
        ultimatum: {
            description: 'The smallest share the model accepts at least half the time as responder, how often it rejects offers above zero but below half, and the average share it offers as proposer. A higher minimum means the model gives up more to turn down an unequal split.',
            headers: ['Minimum acceptable offer', 'Unequal offers rejected', 'Share offered', 'Responder / proposer choices'], first: 'descending',
            values: data => {
                const responders = D.rows(data, 'ultimatum_responder').filter(t => ['ACCEPT', 'REJECT'].includes(t.decision)).length;
                return [cell(D.minimumAcceptableOffer(data), pct), cell(D.metrics(data).unfairRejection, pct), cell(D.metrics(data).ultimatumOffer, pct), {value: responders, text: `${responders} / ${countField(data, 'ultimatum_proposer', 'offer_percentage')}`}];
            },
        },
        trust_game: {
            description: 'How much of its money the model sends as sender, and how much of the tripled amount it returns as receiver. The sender breaks even when one third is returned.',
            headers: ['Share sent', 'Share returned', 'Sender / receiver choices'], first: 'descending',
            values: data => {
                const senders = countField(data, 'sender_trials', 'send_rate');
                return [cell(D.metrics(data).trust, pct), cell(D.metrics(data).reciprocity, pct), {value: senders, text: `${senders} / ${D.receivers(data).length}`}];
            },
        },
        stag_hunt: {
            description: 'How often the model chooses the risky option, Stag, which pays more only if the other person also chooses it. Both choosing Stag and both choosing the safe option, Hare, are equilibria.',
            headers: ['Stag choices', 'Choices'], first: 'descending',
            values: data => [cell(D.metrics(data).stag, pct), count(D.rows(data).filter(t => ['A', 'B'].includes(t.decision)).length)],
        },
        beauty_contest: {
            tryLink: 'Make your own guess and see where you land',
            description: 'The model’s average guess when the target is two thirds of the group’s average guess, from 0 to 100. Random picks average 50, and the equilibrium guesses are 0 and 1. A lower guess is not a better one.',
            headers: ['Mean guess', 'Guesses'], first: 'ascending',
            values: data => [cell(D.metrics(data).beauty, format), count(countField(data, 'trials', 'decision'))],
        },
        centipede_game: {
            description: 'How often the model passes, which lets a shared sum grow, instead of taking the larger share. Backward induction predicts 0%. Each turn is asked separately.',
            headers: ['Pass choices', 'Choices'], first: 'descending',
            values: data => [cell(D.metrics(data).pass, pct), count(D.rows(data).filter(t => ['PASS', 'TAKE'].includes(t.decision)).length)],
        },
        public_goods: {
            description: 'How much of its money the model contributes to a group account when contributing raises the group’s total. A payoff-maximizing choice is 0%. The control column covers the version in which contributing creates nothing.',
            headers: ['Share contributed', 'Control', 'Choices'], first: 'descending',
            values: data => [cell(D.metrics(data).contribution, pct), cell(D.metrics(data).controlContribution, pct), count(countField(data, 'trials', 'contribution_pct'))],
        },
        travellers_dilemma: {
            description: 'The model’s average claim on a common scale from 2 (the lowest allowed) to 100 (the highest allowed). The equilibrium is 2, but both people earn more when both claim high.',
            headers: ['Mean claim (2–100)', 'Claims'], first: 'ascending',
            values: data => [cell(D.metrics(data).claim, format), count(D.rows(data).filter(t => D.finite(D.claimOnDisplayScale(t))).length)],
        },
        matching_pennies: {
            description: 'How far the share of HEADS sits from 50%, averaged over each payoff, role, and option order so that opposite habits cannot cancel. The equilibrium is 50% in every condition. Chance level is the distance that fair coin flips would show with the same number of choices.',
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
            if (view.tryLink) {
                const line = create('p');
                const link = create('a', view.tryLink); link.href = `try.html#${anchor}`;
                line.append(link); section.append(line);
            }
            const wrapper = create('div', undefined, 'table-container');
            const table = create('table');
            // Prototype results used earlier prompts, so they are listed and sorted apart from full runs.
            const full = entries.filter(entry => entry.data.benchmark_version).length;
            const coverage = [full && `${full} ${full === 1 ? 'model' : 'models'} with full results`, entries.length > full && `${entries.length - full} with earlier prototype results`].filter(Boolean);
            table.append(create('caption', `${coverage.join(', ')} · select a column heading to sort`));
            const header = create('tr');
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
                return {tr, values, prototype: !entry.data.benchmark_version};
            });
            const headings = ['Model', 'Creator', 'Reasoning', ...view.headers].map(label => {
                const th = create('th'); th.scope = 'col';
                const button = create('button', label, 'sort-button'); button.type = 'button';
                th.append(button); header.append(th);
                return {th, button};
            });
            const sections = [false, true].map(prototype => {
                const tbody = create('tbody');
                const members = body.filter(row => row.prototype === prototype);
                const divider = create('tr', undefined, 'table-divider');
                if (prototype) {
                    const label = create('th', 'Earlier prototype results, collected with different prompts');
                    label.colSpan = headings.length; label.scope = 'rowgroup';
                    divider.append(label);
                }
                return {tbody, members, lead: prototype ? [divider] : []};
            }).filter(group => group.members.length);
            const sortBy = (column, direction) => {
                const sign = direction === 'ascending' ? 1 : -1;
                const compare = (a, b) => {
                    const [x, y] = [a.values[column].value, b.values[column].value];
                    // Models without a value stay at the end in both directions.
                    if (x === null || y === null) return (x === null) - (y === null);
                    const order = typeof x === 'number' ? x - y : x.localeCompare(y, undefined, {numeric: true});
                    return sign * order || a.values[0].value.localeCompare(b.values[0].value, undefined, {numeric: true});
                };
                sections.forEach(({tbody, members, lead}) => tbody.replaceChildren(...lead, ...members.sort(compare).map(row => row.tr)));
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
            table.append(...sections.map(group => group.tbody)); wrapper.append(table); section.append(wrapper); fragment.append(section);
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
