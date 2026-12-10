# TokenFlow — LLM Inference Optimization

## Description

TokenFlow is an LLM inference optimization and benchmarking platform that compares baseline and optimized responses, token usage, latency, and estimated cost.

It uses context compression, prompt optimization, model routing, token budgeting, caching, and a hybrid strategy that combines adaptive context compression with calculator-assisted mathematical reasoning.

## Live Demo

**[Launch TokenFlow](https://ydamania4--tokenflow-web.us-east.modal.run/)**

Explore the Playground, Experiments, Benchmarks, Run History, and Workflow. Public browsing is available; live inference and run history require authentication.

### Cloud Deployment

- **Platform:** Modal
- **Backend:** FastAPI and Python 3.11
- **Frontend:** HTML, CSS, JavaScript
- **Security:** Server-side authentication and environment-based secrets

## Objective

Improve answer accuracy while reducing overall token consumption, and evaluate the trade-offs between accuracy, cost, and latency.

## Project Workflow

![TokenFlow Workflow](static/workflow.png)

## Technologies Used

Python · FastAPI · OpenAI API · Anthropic API · Pandas · Tiktoken · SQLite · Matplotlib · Hugging Face Datasets · Jupyter Notebook · HTML/CSS/JavaScript · Modal

## Steps Followed

1. **Baseline inference:** Prepared SQuAD and GSM8K examples and measured accuracy, tokens, and latency.
2. **Optimization:** Implemented context compression, concise prompts, model routing, token budgeting, and session-local caching.
3. **Hybrid inference:** Added weighted adaptive context compression, precise extractive prompting, and safe calculator-assisted arithmetic with fallback.
4. **Advanced evaluation:** Compared baseline and hybrid inference on 200 unseen questions using paired statistical analysis.
5. **Application development:** Integrated the hybrid engine and benchmark dashboard into the FastAPI web interface.
6. **Testing and deployment:** Passed 12 automated tests, verified both task types locally, and redeployed TokenFlow on Modal.

## Performance Results

### Final Independent Benchmark

200 unseen questions (100 extractive QA and 100 arithmetic), 400 successful evaluations, zero recorded request failures.

| Metric | Baseline | Hybrid | Change |
|---|---:|---:|---:|
| Overall accuracy | 54% | 74.5% | +20.5 pp |
| Average tokens | 164.56 | 140.24 | 14.78% fewer |
| Question answering accuracy | 69% | 71% | +2 pp |
| Question answering tokens | 232.54 | 153.55 | 33.97% fewer |
| Mathematical accuracy | 39% | 78% | +39 pp |
| Mathematical tokens | 96.57 | 126.93 | 31.44% more |

Paired bootstrap analysis (2,000 iterations) supports overall accuracy improvement and token reduction at the 95% confidence level. QA accuracy change is statistically inconclusive, and overall mean latency increased by 16.55%.

### Key Findings

- The original context-only strategy reduced tokens by 28.6% without observed accuracy loss on its 40-question benchmark.
- Hybrid optimization improved overall observed accuracy and reduced overall tokens on the separate 200-question benchmark.
- The final 15% token reduction target was narrowly missed (14.78%).

### Live Application Results

| Test | Baseline | Hybrid | Outcome |
|---|---|---|---|
| Extractive QA | Canberra, 95 tokens | Canberra, 73 tokens | Correct answer retained; 23.16% token savings |
| Arithmetic | 54, 71 tokens | 72, 103 tokens | Incorrect answer corrected; 45.1% more tokens |

These are individual functional demonstrations, not aggregate benchmark results.

## Application Screenshots

### Homepage

![TokenFlow Playground](static/screenshots/homepage.jpeg)

### Hybrid Question Answering

![Hybrid QA comparison](static/screenshots/hybrid_qa.jpeg)

### Hybrid Mathematical Reasoning

![Hybrid arithmetic comparison](static/screenshots/hybrid_arithmetic.jpeg)

### Experiments

![Optimization strategies](static/screenshots/experiments.jpeg)

### Benchmarks

![Final independent benchmark comparison](static/screenshots/benchmarks.jpeg)

### Run History

![Run history](static/screenshots/run_history.jpeg)

## Installation and Setup

1. Clone the repository and install dependencies.

```powershell
git clone https://github.com/damaniayesh/TokenFlow.git
cd TokenFlow
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Create a local `.env` file.

```env
OPENAI_API_KEY=your_openai_api_key
TOKENFLOW_ACCESS_PASSWORD=your_local_access_password
```

See `.env.example` for optional Anthropic credentials and model pricing configuration. Never commit credentials.

3. Run tests and launch the application.

```powershell
python -m pytest -q
python app.py
```

Open http://127.0.0.1:7860. Live inference incurs API charges.

## Research References

[LLMLingua](https://arxiv.org/abs/2310.05736) · [RouteLLM](https://github.com/lm-sys/RouteLLM) · [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k)

## Limitations

- Mathematical reasoning requires more tokens and average latency on the final benchmark.
- Individual answers may regress, and exact-match evaluation can penalize equivalent answers.
- Results may not generalize to other datasets, tasks, or models.
- Estimated cost depends on configured pricing.

## Conclusion

TokenFlow improved observed accuracy from 54% to 74.5% while reducing overall token consumption by 14.78% on an independent benchmark. Its deployed interface provides a practical workspace to compare inference strategies and understand their trade-offs.

## Files for GitHub

| File / Directory | Description |
|---|---|
| Notebooks 01–05 | Baseline, optimization, evaluation, and application |
| `06_Advanced_Evaluation_and_Benchmarking.ipynb` | Advanced hybrid evaluation |
| `tokenflow/` | Inference engine and evaluation utilities |
| `app.py` | FastAPI backend |
| `static/` | Interface, workflow, and screenshots |
| `test_engine.py` | Automated tests |
| `evaluation/` | Benchmark results and confidence intervals |
| `modal_app.py` | Cloud deployment configuration |
| `requirements.txt` | Project dependencies |
