//DOM references and navigation labels
const $ = id => document.getElementById(id);

const names = {
    play: 'Playground',
    experiments: 'Experiments',
    benchmarks: 'Benchmarks',
    history: 'Run history',
    workflow: 'Workflow'
};


//Authentication
let authorization = null;

async function authenticatedFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});

    if (!authorization) {
        const password = window.prompt(
            'Enter your TokenFlow access password:'
        );

        if (!password) {
            throw new Error('Access password required.');
        }

        const bytes = new TextEncoder().encode(
            'tokenflow:' + password
        );

        authorization = 'Basic ' + btoa(
            String.fromCharCode(...bytes)
        );
    }

    headers.set('Authorization', authorization);

    const response = await fetch(
        url,
        {...options, headers}
    );

    if (response.status === 401) {
        authorization = null;

        throw new Error(
            'Incorrect access password. Please try again.'
        );
    }

    if (response.status === 503) {
        throw new Error(
            'Inference access is currently unavailable.'
        );
    }

    return response;
}


//Display benchmark tables
function table(rows) {
    const wrap = document.createElement('div');

    wrap.className = 'tablewrap';

    if (!rows.length) {
        wrap.textContent = 'No results yet.';

        return wrap;
    }

    const t = document.createElement('table');

    const keys = Object.keys(rows[0]);

    const header = t.createTHead().insertRow();

    keys.forEach(key => {
        const cell = document.createElement('th');

        cell.textContent = key.replaceAll('_', ' ');

        header.append(cell);
    });

    const body = t.createTBody();

    rows.forEach(row => {
        const tr = body.insertRow();

        keys.forEach(key => {
            const cell = tr.insertCell();

            const value = row[key];

            cell.textContent = value == null
                ? '—'
                : typeof value === 'object'
                    ? JSON.stringify(value)
                    : String(value);
        });
    });

    wrap.append(t);

    return wrap;
}


//Display benchmark summaries and charts
function renderBenchmarks(data, target) {
    if (!data.length) {
        target.textContent = 'No saved benchmark results available.';

        return;
    }

    const groups = new Map();

    //Organize benchmark experiments
    for (const item of data) {
        const [group, filename] = item.name.split(' / ');

        if (!groups.has(group)) {
            groups.set(group, []);
        }

        groups.get(group).push({
            filename: filename || item.name,
            rows: item.rows
        });
    }

    //Create benchmark selector
    const label = document.createElement('label');

    label.textContent = 'Benchmark experiment';

    const selector = document.createElement('select');

    for (const group of [...groups.keys()].reverse()) {
        const option = document.createElement('option');

        option.value = group;
        option.textContent = group;

        selector.append(option);
    }

    label.append(selector);

    const content = document.createElement('div');

    content.style.marginTop = '24px';

    target.append(label, content);

    //Display selected benchmark
    function displayBenchmark() {
        content.replaceChildren();

        const selected = selector.value;

        const records = groups.get(selected);

        for (const record of records) {
            const heading = document.createElement('h2');

            heading.textContent = record.filename
                .replace('.csv', '')
                .replaceAll('_', ' ');

            content.append(
                heading,
                table(record.rows)
            );
        }

        //Display independent validation charts
        if (selected.startsWith('Independent efficiency validation')) {
            const charts = [
                {
                    name: 'Overall performance comparison',
                    file: 'performance_comparison.png'
                },
                {
                    name: 'Task-wise token consumption',
                    file: 'task_token_comparison.png'
                }
            ];

            for (const chart of charts) {
                const heading = document.createElement('h2');

                heading.textContent = chart.name;

                const image = document.createElement('img');

                image.className = 'workflow';

                image.alt = chart.name;

                image.style.marginBottom = '24px';

                image.onerror = () => {
                    image.hidden = true;

                    const message = document.createElement('p');

                    message.textContent = 'Saved chart is unavailable.';

                    image.after(message);
                };

                content.append(heading, image);

                image.src = '/api/benchmark-chart/' + chart.file;
            }
        }
    }

    selector.onchange = displayBenchmark;

    displayBenchmark();
}


//Load benchmark results and execution history
async function load(page) {
    const target = $(
        page === 'history'
            ? 'historyData'
            : 'benchData'
    );

    target.textContent = 'Loading...';

    try {
        const response = page === 'history'
            ? await authenticatedFetch('/api/history')
            : await fetch('/api/benchmarks');

        if (!response.ok) {
            throw new Error('Unable to load results.');
        }

        const data = await response.json();

        target.replaceChildren();

        //Display execution history
        if (page === 'history') {
            const rows = data.flatMap(x =>
                x.metrics.map(m => ({
                    run: x.id,
                    time: x.timestamp,
                    ...m
                }))
            );

            target.append(table(rows));
        }

        //Display benchmark dashboard
        else {
            renderBenchmarks(data, target);
        }

    } catch (error) {
        target.textContent = error.message;
    }
}


//Workspace navigation
function show(page) {
    document.querySelectorAll('.page').forEach(x => {
        x.hidden = x.id !== page;
    });

    document.querySelectorAll('[data-page]').forEach(x => {
        x.classList.toggle(
            'active',
            x.dataset.page === page
        );
    });

    $('crumb').textContent = names[page];

    if (['history', 'benchmarks'].includes(page)) {
        load(page);
    }
}

document.querySelectorAll('[data-page]').forEach(b => {
    b.onclick = () => show(b.dataset.page);
});


//Create new experiment
$('new').onclick = () => {
    show('play');

    $('question').value = '';
    $('context').value = '';

    $('question').focus();
};


//Optimization strategies
const strategies = {
    hybrid: 'Adaptive context compression and calculator-assisted reasoning',
    efficiency: 'Apply adaptive context compression to reduce QA token consumption',
    accuracy: 'Apply adaptive context compression and improve mathematical reasoning',
    context: 'Select relevant context sentences',
    concise: 'Reduce unnecessary explanation',
    routing: 'Select a task-appropriate model',
    budget: 'Limit completion budget with truncation recovery',
    combined: 'Combine all four original optimization strategies'
};


//Display strategy information
function updateStrategyHint() {
    const mode = $('mode').value;
    const task = $('task').value;
    let description = strategies[mode];
    if (mode === 'efficiency' && task === 'extractive_qa') {
        description = 'Compresses the supplied context while preserving relevant question terms.';
    }

    else if (mode === 'efficiency') {
        description = 'Uses the original prompt for this task. Select Extractive QA and provide context to use adaptive compression.';
    }

    else if (mode === 'accuracy' && task === 'arithmetic') {
        description = 'Requests brief calculations before the final answer. This may increase token consumption and response latency.';
    }

    else if (mode === 'accuracy' && task === 'extractive_qa') {
        description = 'Applies the same adaptive context compression as Efficiency mode.';
    }

    else if (mode === 'accuracy' && task === 'general') {
        description = 'Uses the original inference behavior for general tasks.';
    }

    $('strategyHint').textContent = description;
}

$('mode').onchange = updateStrategyHint;
$('task').onchange = updateStrategyHint;
updateStrategyHint();

//Display experiments
for (const [mode, description] of Object.entries(strategies)) {
    const d = document.createElement('div');
    d.className = 'strategy';
    const label = document.createElement('span');
    const title = document.createElement('strong');
    title.textContent = mode.charAt(0).toUpperCase() + mode.slice(1);
    const details = document.createElement('p');
    details.textContent = description;
    label.append(title, details);
    const b = document.createElement('button');

    b.className = 'new';
    b.textContent = 'Configure ↗';

    b.onclick = () => {
        $('mode').value = mode;

        updateStrategyHint();

        show('play');
    };

    d.append(label, b);

    $('strategies').append(d);
}

//Provider and model configuration
$('provider').onchange = () => {
    const open = $('provider').value === 'openai';

    $('model').value = open
        ? 'gpt-4.1-mini'
        : '';

    $('small').value = open
        ? 'gpt-4o-mini'
        : '';
};


//Performance metric formatting
const total = r => r.input_tokens + r.output_tokens;

const money = v => v == null
    ? 'unavailable'
    : '$' + v.toFixed(6);

    const meta = r =>
        `${total(r)} tokens · ${r.latency.toFixed(2)} s · ${money(r.cost)} · ${r.model} · ${r.calls} call(s)${r.fallback ? ' · Fallback used' : ''}`;


//Execute inference comparison
$('form').onsubmit = async e => {
    e.preventDefault();

    $('run').disabled = true;

    $('status').textContent = 'Preparing inference comparison...';

    try {
        const fields = [
            'question',
            'context',
            'task',
            'provider',
            'model',
            'small',
            'mode'
        ];

        const payload = Object.fromEntries(
            fields.map(k => [k, $(k).value])
        );

        $('status').textContent =
            'Running baseline and optimized inference...';

        const response = await authenticatedFetch(
            '/api/compare',
            {
                method: 'POST',

                headers: {
                    'Content-Type': 'application/json'
                },

                body: JSON.stringify(payload)
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                typeof data.detail === 'string'
                    ? data.detail
                    : 'Invalid request.'
            );
        }

        const b = data.baseline;

        const o = data.optimized;

        //Display generated responses
        $('base').textContent = b.text;

        $('opt').textContent = o.text;

        $('baseMeta').textContent = meta(b);

        $('optMeta').textContent = meta(o);

        //Calculate token savings
        $('tokens').textContent = total(b)
            ? (100 * (1 - total(o) / total(b))).toFixed(1) + '%'
            : '—';

        //Calculate inference cost savings
        $('cost').textContent = b.cost > 0 && o.cost != null
            ? (100 * (1 - o.cost / b.cost)).toFixed(1) + '%'
            : '—';

        //Display technical details
        $('trace').textContent = JSON.stringify(
            [b, o].map(({text, ...m}) => m),
            null,
            2
        );

        //Display inference completion status
        const completed = ['stop', 'end_turn'];

        if (!completed.includes(b.finish) || !completed.includes(o.finish)) {
            $('status').textContent =
                'Comparison contains an incomplete response. Review the optimization trace.';
        }

        else {
            $('status').textContent =
                'Comparison complete. Quality requires independent evaluation.';
        }

    } catch (error) {
        $('status').textContent = error.message;

    } finally {
        $('run').disabled = false;
    }
};


//Copy generated responses
document.querySelectorAll('[data-copy]').forEach(b => {
    b.onclick = async () => {
        try {
            await navigator.clipboard.writeText(
                $(b.dataset.copy).textContent
            );

            b.textContent = 'Copied';

        } catch (error) {
            b.textContent = 'Copy unavailable';
        }
    };
});