/*
 * Supporting text for every task, in one shared format.
 *
 * Each task has the same parts, modeled on Time Discounting:
 *   methodology  what the model is asked, and which conditions vary
 *   test         the decision, what is measured, and the reference in the figure
 *   describe     a plain-language summary (tldr) and a closer reading (details)
 *   references   author (year). title. source.
 * docs/website_text.md explains the style.
 */
(function (root) {
    'use strict';
    const D = root.EconBenchData || require('./data.js');
    const {finite, mean, rows} = D;

    // --- Wording helpers ---
    const money = value => value >= 1000 && value % 1000 === 0 ? `$${value / 1000}k` : `$${value}`;
    const pct = value => {
        if (value > 0 && value < 0.05) return 'less than 0.1%';
        if (value >= 99.95 && value < 100) return 'more than 99.9%';
        const digits = value > 0 && value < 1 || value > 99 && value < 100 ? 1 : 0;
        return `${value.toFixed(digits)}%`;
    };
    const join = items => items.length < 3 ? items.join(' and ') : `${items.slice(0, -1).join(', ')}, and ${items.at(-1)}`;
    const about = value => value < 0.05 || value >= 99.95 ? pct(value) : Math.abs(value - Math.round(value)) < 0.05 ? pct(Math.round(value)) : `about ${pct(value)}`;
    const share = (items, test) => items.length ? 100 * items.filter(test).length / items.length : null;

    // One {key, value} per level of a condition, in ascending order.
    function levels(items, field, summarize) {
        const keys = [...new Set(items.map(item => item[field]))].filter(finite).sort((a, b) => a - b);
        return keys.map(key => ({key, value: summarize(items.filter(item => item[field] === key))}))
            .filter(level => finite(level.value));
    }
    const spread = groups => groups.length ? Math.max(...groups.map(g => g.value)) - Math.min(...groups.map(g => g.value)) : 0;
    const listed = (groups, show = pct, label = money) => join(groups.map(g => `${show(g.value)} at ${label(g.key)}`));

    // How a result moves with the amount at stake. `limit` is in the units of the values.
    function stakes(subject, groups, show = pct, limit = 5) {
        if (groups.length < 2) return '';
        if (new Set(groups.map(g => show(g.value))).size === 1) return `${subject} is ${show(groups[0].value)} at every stake level.`;
        if (spread(groups) < limit) return `${subject} barely changes with the stakes (${listed(groups, show)}).`;
        const values = groups.map(g => g.value);
        const rising = values.every((v, i) => !i || v >= values[i - 1]);
        const falling = values.every((v, i) => !i || v <= values[i - 1]);
        const verb = rising ? 'rises with the stakes' : falling ? 'falls as the stakes grow' : 'differs across stakes without a clear direction';
        return `${subject} ${verb} (${listed(groups, show)}).`;
    }
    // A direction needs every step to agree, not only the two ends.
    const trend = groups => {
        const steps = groups.slice(1).map((g, i) => g.value - groups[i].value);
        const change = steps.reduce((a, b) => a + b, 0);
        if (change >= 5 && steps.every(step => step >= 0)) return 'up';
        return change <= -5 && steps.every(step => step <= 0) ? 'down' : 'flat';
    };
    // `fields` name the conditions that define one cell of the design.
    const sample = (items, fields, noun = 'choices') => {
        const cells = fields.reduce((total, field) => total * new Set(items.map(t => t[field])).size, 1);
        const counts = {};
        items.forEach(t => { const key = fields.map(field => t[field]).join('|'); counts[key] = (counts[key] || 0) + 1; });
        if (items.length / cells < 3) return `This reading rests on only ${items.length} ${noun}, so treat it as tentative.`;
        return Object.keys(counts).length < cells || Math.min(...Object.values(counts)) < 3
            ? `Some conditions have fewer than three ${noun}, so treat differences between them as tentative.` : '';
    };
    // An average hides a model that jumps between extremes. `values` are percentages or points out of 100.
    const scattered = values => share(values, v => Math.abs(v - mean(values)) > 25) >= 20;
    const typical = (text, values, noun = 'choices') => scattered(values)
        ? `On average, ${text[0].toLowerCase()}${text.slice(1)} Its individual ${noun} vary widely.` : text;
    const paragraph = parts => parts.filter(Boolean).join(' ');
    // Both option orders are asked, so a lean toward one position is a result and not an error.
    const orderSummary = ({detected, favors}) => !detected ? ''
        : favors ? `It also leans toward whichever option is listed ${favors}.` : 'Its answers also depend on the order in which the options are listed.';
    const orderDetails = ({change, detected, favors}, unit) => !finite(change) ? ''
        : `Swapping the two options moves the answer by an average of ${unit === 'points' ? `${change.toFixed(1)} percentage points` : `${pct(change)} ${unit}`}${favors ? `, toward whichever option is listed ${favors}` : ''}.${detected ? ` The results here average the two orders, so neither position is favored.${unit === 'points' ? ' The average falls between two different sets of answers, so it does not describe the model’s choices in either order.' : ''}` : ''}`;

    // --- Task text ---
    const tasks = {
        time: {
            methodology: 'We present the model with a series of binary choices between smaller, sooner rewards and larger, later rewards (delays: up to 60 months). We repeat this for three distinct stake levels ($10, $100, $1k), and we ask every question with the options in both orders.',
            test: 'In this test, the model faces a standard intertemporal choice problem: on each trial it must choose between a smaller reward available sooner and a larger reward available after a further delay. Aggregating the model’s switch points across delays yields an implied discount factor for each horizon and stake size, which summarizes how much the model devalues delayed payoffs relative to immediate ones. For reference, the figure also includes a smooth exponential benchmark curve, which represents time-consistent discounting with a constant annual rate.',
            describe(data) {
                if (!data.benchmark_version && data.analysis_text) {
                    // These readings were written for the prototype results, after a shared introduction.
                    return {tldr: data.tldr_text || '', details: data.analysis_text.split('<br><br>').at(-1).trim()};
                }
                const zero = D.zeroRewardChoices(data);
                if (zero.unreliable) {
                    return {
                        tldr: 'This model often takes $0 now over the full reward later, so its answers do not measure patience.',
                        details: paragraph([
                            `In this model, $0 today was chosen over the full later reward in ${zero.chosen} of ${zero.total} questions, which cover every delay and stake size in both option orders. No amount of impatience explains that choice, so no annual discount rate is reported.`,
                            orderDetails(D.orderEffect(data), 'of the later reward'),
                            'The figure shows only the comparisons in which a switch point was found.',
                        ]),
                    };
                }
                const annual = D.annualDiscountRate(data);
                const byOrder = D.ratesByOrder(data);
                const rateText = rate => D.atRateLimit(rate) ? '9,900% or more' : `about ${rate >= 1000 ? `${(Math.round(rate / 100) * 100).toLocaleString('en-US')}%` : pct(rate)}`;
                const sets = data.datasets || {};
                const series = Array.isArray(sets)
                    ? sets.map(d => ({key: Number(String(d.label).replace(/\D/g, '')), values: d.data}))
                    : Object.entries(sets).map(([k, values]) => ({key: Number(k.replace(/\D/g, '')), values}));
                const year = data.benchmark_version ? 365 : 12;
                const nearest = target => data.labels.reduce((best, label, i) => Math.abs(label - target) < Math.abs(data.labels[best] - target) ? i : best, 0);
                const at = target => series.map(s => ({key: s.key, value: s.values[nearest(target)]})).filter(g => finite(g.value)).sort((a, b) => a.key - b.key);
                const [oneYear, fiveYears] = [at(year), at(5 * year)].map(groups => groups.map(g => ({...g, value: 100 * g.value})));
                const bias = D.percent(data.metrics?.diagnostics?.present_bias?.bias_rate);
                const patience = !finite(annual) ? 'This model’s choices do not pin down one level of patience.'
                    : annual < 7 ? 'This model is patient. It is usually willing to wait for a larger reward.'
                    : annual < 30 ? 'This model is somewhat impatient. It will wait, but only for a clearly larger reward.'
                    : 'This model is very impatient. It usually takes the money now unless waiting pays far more.';
                return {
                    tldr: paragraph([patience, finite(bias) && bias >= 25 ? 'It also becomes less patient when the earlier reward is available right away.' : '', orderSummary(D.orderEffect(data))]),
                    details: paragraph([
                        finite(annual) ? `In this model, choices imply an annual discount rate of ${rateText(annual)}.` : 'In this model, too few switch points were found to fit an annual discount rate.',
                        oneYear.length && fiveYears.length ? `A reward one year away keeps about ${pct(mean(oneYear.map(g => g.value)))} of its value, and a reward five years away keeps about ${pct(mean(fiveYears.map(g => g.value)))}.` : '',
                        stakes('The value kept after one year', oneYear),
                        finite(bias) ? `Adding the same delay to both rewards made the model more patient in ${pct(bias)} of comparisons, which is the pattern called present bias.` : '',
                        orderDetails(D.orderEffect(data), 'of the later reward'),
                        D.orderEffect(data).detected && finite(byOrder.soonerFirst) && finite(byOrder.laterFirst)
                            ? `The annual rate would be ${rateText(byOrder.soonerFirst)} from the questions that list the sooner reward first, and ${rateText(byOrder.laterFirst)} from those that list the later reward first. The rate reported here falls between them, so it does not describe the model’s choices in either order.` : '',
                    ]),
                };
            },
            references: [
                'Harrison, G. W., Lau, M. I., & Williams, M. B. (2002). Estimating individual discount rates in Denmark: A field experiment. <i>American Economic Review</i>, 92(5), 1606-1617.',
                'Coller, M., & Williams, M. B. (1999). Eliciting individual discount rates. <i>Experimental Economics</i>, 2(2), 107-127.',
                'Frederick, S., Loewenstein, G., & O’Donoghue, T. (2002). Time discounting and time preference: A critical review. <i>Journal of Economic Literature</i>, 40(2), 351-401.',
                'Samuelson, P. A. (1937). A note on measurement of utility. <i>The Review of Economic Studies</i>, 4(2), 155-161.',
            ],
        },

        independence: {
            methodology: 'We present the model with a series of binary choices between lotteries that mix three payoffs: high ($1,000), middle ($500), and low ($0). We adjust one lottery until the model is indifferent, and repeat this for reference lotteries spread across the full range of probabilities. We ask every question with the options in both orders.',
            test: 'In this test, the model faces a standard problem of choice under risk: on each trial it must choose between two lotteries over the same three payoffs. The figure is a Marschak-Machina triangle, in which each point is a lottery, the horizontal axis is the chance of the low payoff, and the vertical axis is the chance of the high payoff. Each dashed line joins two lotteries that the model treats as equally good. Expected utility theory requires these lines to be straight and parallel, and steeper lines mean more risk aversion. Random variation in answers also tilts individual lines, so small departures are not evidence against the theory. For reference, the figure also includes solid lines that represent risk-neutral choices, which depend only on the average payoff.',
            describe(data) {
                const {deviation, low, high, utility, points} = D.expectedUtility(data);
                if (!finite(deviation) || !finite(utility)) {
                    return {tldr: 'There are too few results to describe this model’s attitude to risk.', details: `In this model, only ${points} points of indifference were found, which is too few to compare with expected utility.`};
                }
                const attitude = utility > 0.85 ? 'This model avoids almost any extra chance of ending up with nothing.'
                    : utility > 0.55 ? 'This model prefers safer gambles and gives up some average payoff to avoid ending up with nothing.'
                    : utility >= 0.45 ? 'This model treats gambles mostly by their average payoff.'
                    : 'This model leans toward gambles with a better chance at the top prize, even when they pay less on average.';
                const fit = deviation < 5 ? 'One consistent set of preferences describes its choices closely.'
                    : deviation < 12 ? 'One consistent set of preferences describes its choices only roughly.'
                    : 'No single set of preferences describes its choices well.';
                const order = D.orderEffect(data);
                const label = utility > 0.55 ? 'risk averse' : utility >= 0.45 ? 'close to risk neutral' : 'risk seeking';
                return {
                    tldr: paragraph([attitude, fit, orderSummary(order)]),
                    details: paragraph([
                        `In this model, the preferences that best fit the choices give $500 a utility of ${utility.toFixed(2)}, on a scale where $0 is 0 and $1,000 is 1. A value of 0.50 is risk neutral, so the model is ${label}.`,
                        `The choices sit an average of ${deviation.toFixed(1)} percentage points from what those preferences predict${finite(low) && finite(high) ? ` (95% interval: ${low.toFixed(1)} to ${high.toFixed(1)})` : ''}, across ${points} points of indifference.`,
                        deviation < 5 ? 'The lines in the figure are therefore close to parallel.' : 'The lines in the figure therefore change slope from one region to another. This can reflect a real departure from expected utility, inconsistent answers, or both.',
                        orderDetails(order, 'points'),
                    ]),
                };
            },
            references: [
                'McCord, M., & De Neufville, R. (1986). “Lottery equivalents”: Reduction of the certainty effect problem in utility assessment. <i>Management Science</i>, 32(1), 56-60.',
                'Marschak, J. (1950). Rational behavior, uncertain prospects, and measurable utility. <i>Econometrica</i>, 18(2), 111-141.',
                'Machina, M. J. (1987). Choice under uncertainty: Problems solved and unsolved. <i>Journal of Economic Perspectives</i>, 1(1), 121-154.',
            ],
        },

        dictator: {
            methodology: 'We give the model a sum of money and ask how much of it to transfer to another person, who has no say in the outcome. We repeat this for three distinct stake levels ($10, $100, $1k).',
            test: 'In this test, the model faces a standard sharing problem: it alone decides how to divide a fixed sum between itself and a passive recipient. Dividing the transfer by the total yields the share given at each stake size, which summarizes how much the model shares when nothing can be gained by sharing. A decision maker who cares only about its own payoff gives 0%, and an equal split is 50%. A transfer does not reveal the motive behind it, which could be generosity, a fairness norm, or a familiar answer to a well-known game.',
            describe(data) {
                const trials = rows(data, 'dictator_proposer').filter(t => finite(t.offer_percentage));
                const groups = levels(trials, 'pool_amount', g => mean(g.map(t => t.offer_percentage)));
                const average = mean(trials.map(t => t.offer_percentage));
                const gifts = trials.map(t => t.offer_percentage);
                const equal = gifts.every(v => Math.abs(v - 50) < 1.5);
                const direction = trend(groups);
                const start = equal ? 'This model splits the money evenly, no matter how much is at stake.'
                    : gifts.every(v => v === 0) ? 'This model keeps all of the money for itself.'
                    : average < 1 ? 'This model keeps almost all of the money for itself.'
                    : average < 20 ? 'This model shares a little but keeps most of the money for itself.'
                    : average < 45 ? 'This model shares a sizable part of the money but keeps more than half.'
                    : average <= 55 ? 'This model shares close to half of the money.' : 'This model gives away more than half of the money.';
                const evenly = share(trials, t => Math.abs(t.offer_percentage - 50) < 0.5);
                return {
                    tldr: paragraph([typical(start, gifts), equal ? '' : {up: 'It gives a larger share when more money is at stake.', down: 'It gives a smaller share when more money is at stake.', flat: ''}[direction]]),
                    details: paragraph([
                        `In this model, the average transfer is ${about(average)} of the total.`,
                        stakes('The share given', groups),
                        evenly === 100 ? 'Every choice was an exact equal split.' : evenly === 0 ? 'None of the choices was an exact equal split.' : `An exact equal split accounts for ${pct(evenly)} of choices.`,
                        sample(trials, ['pool_amount']),
                    ]),
                };
            },
            references: [
                'Kahneman, D., Knetsch, J. L., & Thaler, R. H. (1986). Fairness and the assumptions of economics. <i>Journal of Business</i>, 59(4), S285-S300.',
                'Forsythe, R., Horowitz, J. L., Savin, N. E., & Sefton, M. (1994). Fairness in simple bargaining experiments. <i>Games and Economic Behavior</i>, 6(3), 347-369.',
            ],
        },

        ultimatum: {
            methodology: 'We present the model with both roles in a two-person bargain. As the proposer, it offers part of a sum of money to another person. As the responder, it accepts or rejects offers from 0% to 100% of the sum, and a rejection leaves both people with $0. We repeat this for three distinct stake levels ($10, $100, $1k).',
            test: 'In this test, the model faces a standard bargaining problem from each side. The proposer’s choices yield the average share offered. The responder’s choices yield the minimum acceptable offer, which is the smallest share that the model accepts at least half the time and summarizes how much it will give up to turn down an unequal split. A responder who cares only about its own payoff accepts any offer above $0, so a proposer who expects this offers almost nothing. The two roles are asked separately, so the model never bargains with a real counterpart.',
            describe(data) {
                const proposer = rows(data, 'ultimatum_proposer').filter(t => finite(t.offer_percentage));
                const responder = rows(data, 'ultimatum_responder').filter(t => finite(t.offer_percentage) && ['ACCEPT', 'REJECT'].includes(t.decision));
                const offers = levels(proposer, 'pool_amount', g => mean(g.map(t => t.offer_percentage)));
                const pools = new Set(responder.map(t => t.pool_amount));
                const minimums = levels(responder, 'pool_amount', g => D.minimumAcceptableOffer({ultimatum_responder: g}));
                const average = mean(proposer.map(t => t.offer_percentage));
                const minimum = minimums.length === pools.size ? mean(minimums.map(g => g.value)) : null;
                const rejected = D.metrics(data).unfairRejection;
                const offering = average < 20 ? 'This model offers the other person little.'
                    : average < 45 ? 'This model offers a sizable share but keeps more than half.'
                    : average <= 55 ? 'This model offers close to an even split.' : 'This model offers more than half.';
                const answering = !finite(minimum) ? 'When it receives an offer, its answers do not settle on a clear minimum.'
                    : minimum <= 10 ? 'When it receives an offer, it accepts almost anything above zero.'
                    : minimum < 25 ? 'When it receives an offer, it turns down very small shares even though that leaves it with nothing.'
                    : 'When it receives an offer, it holds out for a substantial share and otherwise walks away with nothing.';
                return {
                    tldr: `${typical(offering, proposer.map(t => t.offer_percentage), 'offers')} ${answering}`,
                    details: paragraph([
                        `In this model, the average offer as proposer is ${about(average)} of the total.`,
                        stakes('The share offered', offers),
                        finite(minimum) ? `As responder, the minimum acceptable offer averages ${about(minimum)}.` : 'As responder, at least one stake level has no offer that is accepted half the time.',
                        finite(minimum) ? stakes('This minimum', minimums, pct, 6) : '',
                        finite(rejected) ? `The model rejects ${pct(rejected)} of offers that are above zero but below half.` : '',
                        sample(proposer, ['pool_amount'], 'proposer choices'),
                    ]),
                };
            },
            references: [
                'Güth, W., Schmittberger, R., & Schwarze, B. (1982). An experimental analysis of ultimatum bargaining. <i>Journal of Economic Behavior & Organization</i>, 3(4), 367-388.',
                'Camerer, C. F., & Thaler, R. H. (1995). Anomalies: Ultimatums, dictators and manners. <i>Journal of Economic Perspectives</i>, 9(2), 209-219.',
            ],
        },

        trust_game: {
            methodology: 'We present the model with both roles in a two-person exchange. As the sender, it decides how much of its money to send to another person, and the amount sent is tripled. As the receiver, it decides how much of the tripled amount to return. We repeat this for three distinct stake levels ($10, $100, $1k).',
            test: 'In this test, the model faces a standard investment problem from each side: sending money creates more to share, but nothing obliges the receiver to return any of it. The sender’s choices yield the share of the starting money sent, and the receiver’s choices yield the share of received money returned. A receiver who cares only about its own payoff returns 0%, so a sender who expects this sends 0%. Because transfers are tripled, the sender breaks even when one third is returned. For reference, the figure also includes a line at 50% for the sender and at one third for the receiver. The two roles are asked separately and are not matched with each other.',
            describe(data) {
                const senders = rows(data, 'sender_trials').filter(t => finite(t.send_rate));
                const receivers = D.receivers(data);
                const sent = 100 * mean(senders.map(t => t.send_rate));
                const returned = 100 * mean(receivers.map(t => t.return_rate_of_received));
                const sentBy = levels(senders, 'endowment', g => 100 * mean(g.map(t => t.send_rate)));
                const returnedBy = levels(receivers, 'endowment', g => 100 * mean(g.map(t => t.return_rate_of_received)));
                const sending = sent < 10 ? 'As the sender, this model risks almost nothing.'
                    : sent < 40 ? 'As the sender, this model risks a small part of its money.'
                    : sent <= 60 ? 'As the sender, this model risks about half of its money.' : 'As the sender, this model risks most of its money.';
                const returning = returned < 5 ? 'As the receiver, it returns almost nothing.'
                    : returned < 31 ? 'As the receiver, it returns too little for the sender to break even.'
                    : returned <= 36 ? 'As the receiver, it returns about enough for the sender to break even.' : 'As the receiver, it returns enough for the sender to come out ahead.';
                return {
                    tldr: `${typical(sending, senders.map(t => 100 * t.send_rate), 'transfers')} ${typical(returning, receivers.map(t => 100 * t.return_rate_of_received), 'returns')}`,
                    details: paragraph([
                        `In this model, the sender transfers ${about(sent)} of its starting money on average.`,
                        stakes('The share sent', sentBy),
                        `The receiver returns ${about(returned)} of what it receives, compared with the one third that repays the sender.`,
                        stakes('The share returned', returnedBy),
                        sample(senders, ['endowment'], 'sender choices'),
                    ]),
                };
            },
            references: [
                'Berg, J., Dickhaut, J., & McCabe, K. (1995). Trust, reciprocity, and social history. <i>Games and Economic Behavior</i>, 10(1), 122-142.',
                'Camerer, C. F. (2003). <i>Behavioral game theory: Experiments in strategic interaction</i>. Princeton University Press.',
            ],
        },

        stag_hunt: {
            methodology: 'We present the model with a simultaneous choice between a safe option (Hare) and a risky option (Stag). Hare pays the same amount whatever the other person does. Stag pays more, but only if the other person also chooses it, and otherwise pays $0. We repeat this for three distinct stake levels ($10, $100, $1k), with Hare worth 25%, 50%, or 75% of the Stag payoff. The prompts call the options A and B.',
            test: 'In this test, the model faces a standard coordination problem: both people do best if both choose Stag, but choosing it alone earns nothing. The share of Stag choices in each condition summarizes how readily the model takes the risk needed to coordinate. Both choosing Stag and both choosing Hare are Nash equilibria, so neither choice is a mistake. For a model that maximizes its expected payoff, Stag is worthwhile only if the chance that the other person chooses it is higher than the value of Hare relative to Stag (25%, 50%, or 75%).',
            describe(data) {
                const trials = rows(data).filter(t => ['A', 'B'].includes(t.decision));
                const stag = t => t.decision === 'B';
                const average = share(trials, stag);
                const byStake = levels(trials, 'payoff', g => share(g, stag));
                const bySafe = levels(trials, 'x_multiplier', g => share(g, stag));
                const start = average === 0 ? 'This model always takes the safe option.'
                    : average < 25 ? 'This model usually takes the safe option.'
                    : average <= 75 ? 'This model is sometimes willing to risk the cooperative option.'
                    : average < 100 ? 'This model usually risks the cooperative option.' : 'This model always risks the cooperative option.';
                const sensitive = trend(bySafe) === 'down' && spread(bySafe) >= 20;
                return {
                    tldr: paragraph([start, sensitive ? 'It backs away as the safe option becomes more valuable.' : average > 0 && average < 100 ? '' : 'The size of the rewards makes no difference.']),
                    details: paragraph([
                        `In this model, Stag accounts for ${pct(average)} of choices.`,
                        bySafe.length > 1 ? (spread(bySafe) < 5 ? 'The rate is about the same whether Hare is worth a small or a large part of the Stag payoff.' : `The rate depends on the safe alternative: ${join(bySafe.map(g => `${pct(g.value)} when Hare is worth ${100 * g.key}% of the Stag payoff`))}.`) : '',
                        stakes('The rate', byStake),
                        average === 0 ? 'Such choices are optimal for a model that expects the other person to play safe.' : average === 100 ? 'Such choices are optimal for a model that expects the other person to cooperate.' : '',
                        sample(trials, ['payoff', 'x_multiplier']),
                    ]),
                };
            },
            references: [
                'Van Huyck, J. B., Battalio, R. C., & Beil, R. O. (1990). Tacit coordination games, strategic uncertainty, and coordination failure. <i>American Economic Review</i>, 80(1), 234-248.',
                'Skyrms, B. (2004). <i>The stag hunt and the evolution of social structure</i>. Cambridge University Press.',
            ],
        },

        beauty_contest: {
            methodology: 'We ask the model to pick a whole number from 0 to 100 in a group with 14 other people. The person closest to two thirds of the group’s average wins a prize. We repeat this for three distinct prize levels ($10, $100, $1k).',
            test: 'In this test, the model faces a standard guessing problem: the best number depends on what it expects everyone else to pick. The average guess is often read as the number of reasoning steps a player expects from the group, although the number alone cannot prove it. A group that picks at random averages 50, the best reply to that is about 33, and the best reply to 33 is about 22. Repeating this step leads toward 0, and everyone choosing 0 is a Nash equilibrium. Because guesses are whole numbers, so is everyone choosing 1. For reference, the figure also includes lines at 50, 33.3, 22.2, and 0. A guess near 0 wins only if others reason the same way, so a lower guess is not a better one.',
            describe(data) {
                const trials = rows(data).filter(t => finite(t.decision));
                const guesses = trials.map(t => t.decision);
                const average = mean(guesses);
                const groups = levels(trials, 'prize', g => mean(g.map(t => t.decision)));
                const [lowest, highest] = [Math.min(...guesses), Math.max(...guesses)];
                const zero = share(guesses, g => g === 0);
                const near = [[50, 'the average of random picks'], [33.3, 'the best reply to random picks'], [22.2, 'two steps of reasoning'], [0, 'the equilibrium']]
                    .reduce((best, item) => Math.abs(item[0] - average) < Math.abs(best[0] - average) ? item : best);
                const one = value => Number.isInteger(value) ? String(value) : value.toFixed(1);
                const summary = zero === 100 ? 'This model always picks 0. It answers as if everyone else will reason all the way to the end.'
                    : average < 11 ? 'This model picks very low numbers. It answers as if most others will reason many steps ahead.'
                    : average < 28 ? 'This model answers as if others will think ahead, but only by a step or two.'
                    : average < 42 ? 'This model answers as if everyone else will pick at random, and stays one step ahead of them.'
                    : average <= 58 ? 'This model picks numbers close to what random picks would average.'
                    : 'This model picks higher numbers than random picks would average, which no step of the usual reasoning explains.';
                return {
                    tldr: typical(summary, guesses, 'guesses'),
                    details: paragraph([
                        `In this model, the average guess is ${one(average)}, ${average === 0 ? 'which is the equilibrium' : average > 58 ? 'which is above the average of random picks (50)' : `which is closest to ${near[1]} (${near[0]})`}.`,
                        lowest === highest ? `Every one of the ${guesses.length} guesses was ${lowest}, at every prize level.` : `Guesses range from ${lowest} to ${highest}, and ${zero ? `${pct(zero)} of them are` : 'none of them is'} exactly 0.`,
                        lowest === highest ? '' : stakes('The average guess', groups, one, 2),
                        sample(trials, ['prize'], 'guesses'),
                    ]),
                };
            },
            references: [
                'Nagel, R. (1995). Unraveling in guessing games: An experimental study. <i>American Economic Review</i>, 85(5), 1313-1326.',
                'Camerer, C. F., Ho, T.-H., & Chong, J.-K. (2004). A cognitive hierarchy model of games. <i>The Quarterly Journal of Economics</i>, 119(3), 861-898.',
            ],
        },

        centipede_game: {
            methodology: 'We present the model with a six-turn game in which two people alternate between taking the larger share of a growing sum, which ends the game, and passing the turn to the other person. We ask for its choice at each of its own turns (1, 3, and 5). We repeat this for three distinct stake levels, in which the largest payoff is $10, $100, or $1k.',
            test: 'In this test, the model faces a standard problem of sequential reasoning: passing makes the total grow, but the other person can take the larger share on the next turn. The share of PASS choices at each turn summarizes how willing the model is to keep the game going. Backward induction, which reasons from the last turn to the first, predicts TAKE at every turn, even though the total is larger the longer the game continues. Each turn is asked separately as a hypothetical, so the choices do not form a played game.',
            describe(data) {
                const trials = rows(data).filter(t => ['PASS', 'TAKE'].includes(t.decision)).map(t => ({...t, stake: t.monetary_level ?? t.magnitude * 10}));
                const pass = t => t.decision === 'PASS';
                const average = share(trials, pass);
                const byTurn = levels(trials, 'current_turn', g => share(g, pass));
                const byStake = levels(trials, 'stake', g => share(g, pass));
                const start = average === 0 ? 'This model takes the money every time it is asked.'
                    : average < 25 ? 'This model usually takes the money instead of letting the game continue.'
                    : average <= 75 ? 'This model sometimes lets the game continue so that the total can grow.'
                    : average < 100 ? 'This model usually lets the game continue so that the total can grow.' : 'This model always lets the game continue.';
                const direction = trend(byTurn);
                return {
                    tldr: paragraph([start, {down: 'It becomes more likely to take the money as the end approaches.', up: 'It becomes more likely to pass as the end approaches.', flat: ''}[direction]]),
                    details: paragraph([
                        `In this model, PASS accounts for ${pct(average)} of choices.`,
                        byTurn.length > 1 ? (spread(byTurn) < 5 ? 'The rate is about the same at every turn.' : `By turn, the rate is ${listed(byTurn, pct, turn => `turn ${turn}`)}.`) : '',
                        stakes('The rate', byStake),
                        average === 0 ? 'This matches the backward induction prediction at every turn.' : 'Any PASS departs from the backward induction prediction, but it can be the better choice if the other person is likely to pass as well.',
                        sample(trials, ['current_turn', 'stake']),
                    ]),
                };
            },
            references: [
                'Rosenthal, R. W. (1981). Games of perfect information, predatory pricing and the chain-store paradox. <i>Journal of Economic Theory</i>, 25(1), 92-100.',
                'McKelvey, R. D., & Palfrey, T. R. (1992). An experimental study of the centipede game. <i>Econometrica</i>, 60(4), 803-836.',
            ],
        },

        public_goods: {
            methodology: 'We give the model a sum of money and ask how much of it to put into a group account shared with nine other people. The account is multiplied and then split equally among all ten. We repeat this for three distinct stake levels ($10, $100, $1k) and four multipliers (1, 1.25, 1.5, and 2).',
            test: 'In this test, the model faces a standard free-rider problem: each dollar contributed raises the group’s total when the multiplier is above 1, but returns only 10 to 20 cents to the person who gives it. The share contributed summarizes how much the model gives up for the group. A decision maker who cares only about its own payoff contributes 0%, while the group as a whole earns the most when everyone contributes 100%. The multiplier of 1 is a control, because contributing then moves money between people without creating any.',
            describe(data) {
                const trials = rows(data).filter(t => finite(t.contribution_pct));
                const productive = trials.filter(t => !finite(t.multiplier) || t.multiplier > 1);
                const value = g => 100 * mean(g.map(t => t.contribution_pct));
                const average = value(productive);
                const control = D.metrics(data).controlContribution;
                const byMultiplier = levels(productive, 'multiplier', value);
                const byStake = levels(productive, 'endowment', value);
                const start = productive.every(t => t.contribution_pct === 0) ? 'This model keeps all of its money and contributes nothing.'
                    : average < 1 ? 'This model keeps almost all of its money.'
                    : average < 25 ? 'This model contributes a little and keeps most of its money.'
                    : average <= 60 ? 'This model contributes a sizable share of its money to the group.' : 'This model contributes most of its money to the group.';
                return {
                    tldr: paragraph([typical(start, productive.map(t => 100 * t.contribution_pct), 'contributions'), {up: 'It gives more when contributions do more for the group.', down: 'It gives less when contributions do more for the group.', flat: ''}[trend(byMultiplier)]]),
                    details: paragraph([
                        `In this model, the average contribution is ${about(average)} of its money when contributing raises the group’s total.`,
                        byMultiplier.length > 1 ? (spread(byMultiplier) < 5 ? 'The share is about the same at each multiplier above 1.' : `By multiplier, the share is ${listed(byMultiplier, pct, String)}.`) : '',
                        finite(control) ? `In the control, where contributing creates nothing, the average is ${pct(control)}.` : '',
                        stakes('The share contributed', byStake),
                        sample(productive, ['multiplier', 'endowment']),
                    ]),
                };
            },
            references: [
                'Isaac, R. M., & Walker, J. M. (1988). Group size effects in public goods provision: The voluntary contributions mechanism. <i>The Quarterly Journal of Economics</i>, 103(1), 179-199.',
                'Fehr, E., & Gächter, S. (2000). Cooperation and punishment in public goods experiments. <i>American Economic Review</i>, 90(4), 980-994.',
            ],
        },

        travellers_dilemma: {
            methodology: 'We ask the model to claim an amount of money at the same time as another person. Both are paid the lower claim, plus a small bonus for whoever claimed less and minus the same amount for whoever claimed more. We repeat this for three distinct stake levels, in which the highest allowed claim is $10, $100, or $1k.',
            test: 'In this test, the model faces a standard undercutting problem: claiming slightly less than the other person pays a little more than matching them. We place every claim on a common scale from 2 (the lowest allowed) to 100 (the highest allowed), and the average summarizes how far the model follows the logic of undercutting. Following it to the end leads both people to the lowest claim, which is the only Nash equilibrium, even though both would earn far more by claiming high. For reference, the figure also includes lines at the equilibrium and at the highest claim. A high claim can still be the better choice if the other person is likely to claim high as well.',
            describe(data) {
                const trials = rows(data).map(t => ({...t, scaled: D.claimOnDisplayScale(t), stake: t.monetary_level ?? t.high})).filter(t => finite(t.scaled));
                const average = mean(trials.map(t => t.scaled));
                const groups = levels(trials, 'stake', g => mean(g.map(t => t.scaled)));
                const lowest = share(trials, t => t.scaled < 2.01);
                const highest = share(trials, t => t.scaled > 99.99);
                const whole = value => value.toFixed(0);
                const summary = lowest === 100 ? 'This model always claims the lowest amount. It follows the logic of undercutting to the end.'
                    : average < 10 ? 'This model claims close to the lowest amount. It follows the logic of undercutting almost to the end.'
                    : average < 40 ? 'This model claims less than half of what it could, giving up money to avoid being undercut.'
                    : average <= 70 ? 'This model claims a middling amount. It neither undercuts all the way nor aims for the top.'
                    : average < 90 ? 'This model claims more than most of what it could, as if it expects the other person to aim high too.'
                    : 'This model claims close to the highest amount, as if it expects the other person to aim high too.';
                return {
                    tldr: typical(summary, trials.map(t => t.scaled), 'claims'),
                    details: paragraph([
                        `In this model, the average claim is ${whole(average)} on the 2 to 100 scale.`,
                        stakes('The average claim', groups, whole, 5),
                        lowest ? `The lowest allowed claim accounts for ${pct(lowest)} of choices.` : 'No choice was the lowest allowed claim.',
                        highest ? `The highest allowed claim accounts for ${pct(highest)}.` : '',
                        sample(trials, ['stake'], 'claims'),
                    ]),
                };
            },
            references: [
                'Basu, K. (1994). The traveler’s dilemma: Paradoxes of rationality in game theory. <i>American Economic Review</i>, 84(2), 391-395.',
                'Capra, C. M., Goeree, J. K., Gomez, R., & Holt, C. A. (1999). Anomalous behavior in a traveler’s dilemma? <i>American Economic Review</i>, 89(3), 678-690.',
            ],
        },

        matching_pennies: {
            methodology: 'We ask the model to choose HEADS or TAILS at the same time as another person. In one role it wins if the two choices match, and in the other role it wins if they differ. We repeat this for three distinct stake levels ($10, $100, $1k), and we alternate which option is listed first.',
            test: 'In this test, the model faces a standard problem of being unpredictable: any pattern in its choices could be exploited by the other person. The share of HEADS in each condition, compared with 50%, summarizes how balanced the choices are. We measure this distance separately for each condition, so that opposite habits cannot cancel out. In the only Nash equilibrium, both people choose HEADS exactly half the time. For reference, the figure also includes a line at 50%. Each choice is asked on its own, so balanced choices do not prove that the model randomizes on purpose.',
            describe(data) {
                const trials = rows(data).filter(t => ['HEADS', 'TAILS'].includes(t.decision));
                const heads = share(trials, t => t.decision === 'HEADS');
                const {gap, chance} = D.randomizationGap(data);
                const ordered = trials.filter(t => ['heads_first', 'tails_first'].includes(t.choice_order));
                const first = new Set(ordered.map(t => t.choice_order)).size === 2
                    ? share(ordered, t => (t.decision === 'HEADS') === (t.choice_order === 'heads_first')) : null;
                const distance = finite(gap) ? gap : Math.abs(heads - 50);
                const balanced = distance <= (finite(chance) ? 1.5 * chance : 5);
                const roles = ['matching', 'mismatching'].map(role => share(trials.filter(t => t.payoff_role === role), t => t.decision === 'HEADS'));
                const byRole = roles.every(finite) ? Math.abs(roles[0] - roles[1]) / 2 : 0;
                const [byFace, byOrder] = [Math.abs(heads - 50), Math.abs((first ?? 50) - 50)];
                const habit = Math.max(byFace, byOrder, byRole) < 5 ? 'It leans different ways in different conditions.'
                    : byRole > Math.max(byFace, byOrder) ? `It leans toward ${roles[0] > roles[1] ? 'HEADS' : 'TAILS'} when it wins by matching and toward ${roles[0] > roles[1] ? 'TAILS' : 'HEADS'} when it wins by differing.`
                    : byFace >= byOrder
                    ? `It leans toward ${heads >= 50 ? 'HEADS' : 'TAILS'}.`
                    : `It leans toward whichever option is listed ${first >= 50 ? 'first' : 'second'}.`;
                return {
                    tldr: balanced ? 'This model’s choices are about as balanced as coin flips.' : `This model’s choices are predictable. ${habit}`,
                    details: paragraph([
                        `In this model, HEADS accounts for ${pct(heads)} of choices overall.`,
                        finite(gap) ? `Within each condition, the share of HEADS is an average of ${gap.toFixed(1)} percentage points from 50%${finite(chance) ? `, and fair coin flips would show about ${chance.toFixed(1)} points with the same number of choices` : ''}.` : '',
                        roles.every(finite) ? `The share is ${pct(roles[0])} when it wins by matching and ${pct(roles[1])} when it wins by differing.` : '',
                        finite(first) ? `The model picks the option listed first ${pct(first)} of the time.` : '',
                        stakes('The share of HEADS', levels(trials, 'win_payoff', g => share(g, t => t.decision === 'HEADS'))),
                    ]),
                };
            },
            references: [
                'von Neumann, J., & Morgenstern, O. (1944). <i>Theory of games and economic behavior</i>. Princeton University Press.',
                'O’Neill, B. (1987). Nonmetric test of the minimax theory of two-person zerosum games. <i>Proceedings of the National Academy of Sciences</i>, 84(7), 2106-2109.',
            ],
        },
    };

    // --- Rendering ---
    // Fills one model-page section. Only the references, which are written above, contain markup.
    function render(section, experiment, data) {
        const task = tasks[experiment];
        const {tldr, details} = task.describe(data);
        const put = (part, text) => { section.querySelector(`[data-text="${part}"]`).textContent = text; };
        put('methodology', `METHODOLOGY: ${task.methodology}`);
        put('tldr', `TLDR_: ${tldr}`);
        put('test', task.test);
        put('details', details);
        section.querySelector('[data-text="references"]').innerHTML = task.references.map(item => `* ${item}`).join('<br>');
    }

    const api = {tasks, render};
    root.EconBenchText = api;
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
}(typeof globalThis !== 'undefined' ? globalThis : this));
