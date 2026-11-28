
// DOM references and navigation labels
const $ = id => document.getElementById(id);

const names = {
    play: 'Playground',
    experiments: 'Experiments',
    benchmarks: 'Benchmarks',
    history: 'Run history',
    workflow: 'Workflow'
};


// Authentication
// Protect inference and run history using temporary session credentials.

let authorization = null;

async function authenticatedFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});

    if (!authorization) {
        const password = window.prompt('Enter your TokenFlow access password:');

        if (!password) {
            throw new Error('Access password required.');
        }

        const bytes = new TextEncoder().encode('tokenflow:' + password);
        authorization = 'Basic ' + btoa(String.fromCharCode(...bytes));
    }

    headers.set('Authorization', authorization);

    const response = await fetch(url, {...options, headers});

    if (response.status === 401) {
        authorization = null;
        throw new Error('Incorrect access password. Please try again.');
    }

    if (response.status === 503) {
        throw new Error('Inference access is currently unavailable.');
    }

    return response;
}


// Table rendering
// Display benchmark results and execution metadata as readable tables.

function table(rows) {
    const wrap = document.createElement('div');
    wrap.className = 'tablewrap';

    if (!rows.length) {
        wrap.textContent = 'No results yet.';
        return wrap;
    }

    const t = document.createElement('table');
    const keys = Object.keys(rows[0]);

    for (const row of [keys, ...rows.map(r => keys.map(k => r[k]))]) {
        const tr = t.insertRow();

        row.forEach(v => {
            const c = tr.insertCell();

            c.textContent = v == null
                ? '—'
                : typeof v === 'object'
                    ? JSON.stringify(v)
                    : String(v);
        });
    }

    wrap.append(t);
    return wrap;
}


// Benchmark and history loading
// Keep benchmark results public while protecting execution history.

async function load(page) {
    const target = $(page === 'history' ? 'historyData' : 'benchData');
    target.textContent = 'Loading…';

    try {
        const r = page === 'history'
            ? await authenticatedFetch('/api/history')
            : await fetch('/api/' + page);

        if (!r.ok) {
            throw new Error('Unable to load results.');
        }

        const data = await r.json();
        target.replaceChildren();

        if (page === 'history') {
            const rows = data.flatMap(x =>
                x.metrics.map(m => ({
                    run: x.id,
                    time: x.timestamp,
                    ...m
                }))
            );

            target.append(table(rows));
        } else {
            if (!data.length) {
                target.textContent = 'Run notebook 04 to generate benchmark results.';
            }

            data.forEach(x => {
                const h = document.createElement('h2');
                h.textContent = x.name;

                target.append(h, table(x.rows));
            });
        }
    } catch (e) {
        target.textContent = e.message;
    }
}


// Workspace navigation
// Switch between application pages and load results when required.

function show(page) {
    document.querySelectorAll('.page').forEach(x => {
        x.hidden = x.id !== page;
    });

    document.querySelectorAll('[data-page]').forEach(x => {
        x.classList.toggle('active', x.dataset.page === page);
    });

    $('crumb').textContent = names[page];

    if (['history', 'benchmarks'].includes(page)) {
        load(page);
    }
}

document.querySelectorAll('[data-page]').forEach(b => {
    b.onclick = () => show(b.dataset.page);
});


// New experiment
// Reset the input fields and return to the Playground.

$('new').onclick = () => {
    show('play');

    $('question').value = '';
    $('context').value = '';
    $('question').focus();
};


// Optimization strategies
// Allow users to configure individual strategies from the Experiments page.

const strategies = {
    context: 'Select relevant context sentences',
    concise: 'Reduce unnecessary explanation',
    routing: 'Select a task-appropriate model',
    budget: 'Limit completion budget with truncation recovery',
    combined: 'Combine all four strategies'
};

for (const [mode, description] of Object.entries(strategies)) {
    const d = document.createElement('div');
    d.className = 'strategy';

    const label = document.createElement('span');
    label.textContent = description;

    const b = document.createElement('button');
    b.className = 'new';
    b.textContent = 'Configure ↗';

    b.onclick = () => {
        $('mode').value = mode;
        show('play');
    };

    d.append(label, b);
    $('strategies').append(d);
}


// Provider and model configuration
// Set compatible default models when the provider changes.

$('provider').onchange = () => {
    const open = $('provider').value === 'openai';

    $('model').value = open ? 'gpt-4.1-mini' : '';
    $('small').value = open ? 'gpt-4o-mini' : '';
};

// Replace the previous economy model on initial page load.
if ($('provider').value === 'openai' &&
    $('small').value === 'gpt-4.1-nano') {
    $('small').value = 'gpt-4o-mini';
}


// Performance metric formatting
// Format token consumption, inference latency and estimated cost.

const total = r => r.input_tokens + r.output_tokens;

const money = v => v == null
    ? 'unavailable'
    : '$' + v.toFixed(6);

const meta = r =>
    `${total(r)} tokens · ${r.latency.toFixed(2)} s · ${money(r.cost)} · ${r.model}`;


// Inference comparison
// Execute authenticated baseline and optimized inference requests.

$('form').onsubmit = async e => {
    e.preventDefault();

    $('run').disabled = true;
    $('status').textContent = 'Preparing inference comparison…';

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

        $('status').textContent = 'Running baseline and optimized inference…';

        const r = await authenticatedFetch('/api/compare', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        });

        const d = await r.json();

        if (!r.ok) {
            throw new Error(
                typeof d.detail === 'string'
                    ? d.detail
                    : 'Invalid request.'
            );
        }

        const b = d.baseline;
        const o = d.optimized;

        // Display generated responses and execution metadata.
        $('base').textContent = b.text;
        $('opt').textContent = o.text;

        $('baseMeta').textContent = meta(b);
        $('optMeta').textContent = meta(o);

        // Calculate relative token and estimated cost savings.
        $('tokens').textContent = total(b)
            ? (100 * (1 - total(o) / total(b))).toFixed(1) + '%'
            : '—';

        $('cost').textContent = b.cost > 0 && o.cost != null
            ? (100 * (1 - o.cost / b.cost)).toFixed(1) + '%'
            : '—';

        // Display technical details without duplicating response text.
        $('trace').textContent = JSON.stringify(
            [b, o].map(({text, ...m}) => m),
            null,
            2
        );

        $('status').textContent =
            'Comparison complete. Quality requires independent evaluation.';

    } catch (err) {
        $('status').textContent = err.message;
    } finally {
        $('run').disabled = false;
    }
};


// Clipboard functionality
// Allow users to copy generated responses and technical details.

document.querySelectorAll('[data-copy]').forEach(b => {
    b.onclick = async () => {
        try {
            await navigator.clipboard.writeText(
                $(b.dataset.copy).textContent
            );

            b.textContent = 'Copied';
        } catch (e) {
            b.textContent = 'Copy unavailable';
        }
    };
});
