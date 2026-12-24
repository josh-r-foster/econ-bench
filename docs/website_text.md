# Website text

Every task on a model page uses the same parts, in the same order. Time Discounting is the model for style and formatting. The wording for all eleven tasks lives in `web/text.js`, so a change to the format applies to every task.

| Part | Content |
| --- | --- |
| `METHODOLOGY` | What the model is asked, then which conditions vary. Two to five sentences. |
| `TLDR_` | The model's behavior in plain language, without statistics or jargon. |
| Figure | Titled `RESULTS_`, with the role added when a task has two figures. |
| `> DETAILS`, first paragraph | The decision problem, what the measure summarizes, the theoretical benchmark, and any reference line in the figure. |
| `> DETAILS`, second paragraph | The model's numbers, starting with "In this model". It covers the headline, the main conditions, and the stakes. |
| `> REFERENCES` | Author (year). Title. *Source*, volume(issue), pages. |

## Style

- Use "In this test, the model faces a standard ..." to open the first details paragraph.
- Write stake levels as $10, $100, and $1k.
- Write task names in title case, and task actions as the prompt shows them, such as HEADS or PASS.
- Describe behavior. Do not call a choice rational, fair, or trusting on the basis of one task.
- State a benchmark as a prediction, not as the correct answer.
- Do not describe an average as if it were every choice. Say when individual choices vary widely, and use "always", "every", or "nothing" only when it is exact.
- Describe a trend only when every step moves the same way.
- Do not name present bias when the test never delayed the earlier payment.
- When the order of the options matters, say which position the model leans toward. The estimates already average both orders. For Time Discounting, also give the annual rate that each order implies. When the order effect is large, say that the average does not describe either order.
- Say when a result rests on fewer than three choices per condition.

## Model summaries

The `describe` function for each task writes the summary and the second details paragraph from the published results. The prototype Time Discounting files carry individually written text, which the page keeps. Canonical files carry no text.

The results page and the methodology page follow the same task order and names. Each methodology entry has a measure, a benchmark, and a reading.
