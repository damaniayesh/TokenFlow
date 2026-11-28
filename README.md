
# TokenFlow — LLM Inference Optimization

## Description

TokenFlow is an LLM inference optimization and benchmarking platform designed to reduce unnecessary token consumption, inference costs, and response latency while evaluating answer quality.

The project implements context compression, concise prompting, task-based model routing, output token budgeting, and exact-response caching. A custom web interface allows users to compare baseline and optimized inference using real API responses and measured performance metrics.


## Live Demo

TokenFlow is deployed on Modal as a cloud-hosted research workspace for LLM inference optimization and performance benchmarking.

**Live Application:** [Launch TokenFlow](https://ydamania4--tokenflow-web.us-east.modal.run/)

The deployed application provides:

- Interactive inference optimization playground
- Baseline and optimized response comparison
- Token consumption, latency, and estimated cost analysis
- Configurable optimization strategies
- Benchmark and evaluation results
- Optimization traces and workflow visualization

The workspace and benchmark results are publicly accessible. Live inference and execution history require password authentication to protect API credentials and control inference usage.

### Cloud Deployment

- **Platform:** Modal
- **Backend:** FastAPI
- **Frontend:** HTML, CSS, JavaScript
- **Runtime:** Python 3.11
- **Security:** Server-side authentication and environment-based secrets
- **Inference Models:** GPT-4.1-mini and GPT-4o-mini


## Objective

- Reduce unnecessary input and output token consumption.
- Optimize inference costs through task-based model selection.
- Evaluate individual and combined optimization strategies.
- Measure the trade-off between inference efficiency and answer accuracy.
- Develop an interactive workspace for inference experimentation and benchmarking.

## Project Workflow

![TokenFlow Workflow](static/workflow.png)

## Technologies Used

- Python
- OpenAI API
- Anthropic API
- FastAPI
- HTML, CSS and JavaScript
- SQLite
- Pandas
- Matplotlib
- Tiktoken
- Hugging Face Datasets
- Jupyter Notebook

## Steps Followed

### 1. Data Collection and Baseline Inference
Collected extractive question-answering examples from SQuAD and arithmetic reasoning examples from GSM8K.

Established baseline inference using GPT-4.1 Mini and recorded token consumption, response latency, and exact-match accuracy.

### 2. Context Optimization
Implemented question-aware sentence selection to remove unnecessary context while retaining relevant information required to answer the question.

### 3. Prompt Optimization
Introduced concise system instructions to reduce unnecessary explanation and repetition while preserving requested information.

### 4. Model Routing
Implemented task-based routing to select an appropriate model based on the request category.

GPT-4.1 Mini serves as the baseline model, while GPT-4o Mini is used as the economy model for supported tasks.

### 5. Token Budget Optimization
Introduced task-specific output token limits to control response generation. Implemented fallback inference when explicit output truncation is detected.

### 6. Exact-Response Caching
Implemented session-local caching to reuse responses for identical inference requests without making additional API calls.

Cache keys incorporate the provider, model, prompt, system instructions, and output budget.

### 7. Combined Optimization
Combined context compression, concise prompting, model routing, and token budgeting into a single inference strategy.

### 8. Evaluation and Benchmarking
Evaluated six inference strategies across 40 examples, resulting in 240 evaluation attempts.

The evaluation measured:

- Exact-match accuracy
- Input and output token consumption
- Response latency
- Estimated inference cost when pricing is configured
- Request failures
- Quality differences relative to baseline inference

### 9. Performance Analysis
Compared optimization strategies using measured evaluation results and visualized token consumption, response latency, and answer accuracy.

### 10. TokenFlow Application
Developed a custom FastAPI application with an interactive frontend for real-time inference comparisons.

The application includes:

- **Playground:** Compare baseline and optimized responses.
- **Experiments:** Configure individual optimization strategies.
- **Benchmarks:** Explore recorded evaluation results.
- **Run History:** Review local inference execution metadata.
- **Workflow:** Visualize the inference optimization pipeline.

## Performance Results

### Benchmark Evaluation
| Strategy | Accuracy | Mean Tokens | Mean Latency |
|---|---:|---:|---:|
| Baseline | 52.5% | 177.950 | 0.716 s |
| Context | 52.5% | 127.050 | 0.673 s |
| Concise | 47.5% | 186.025 | 0.622 s |
| Routing | 45.0% | 168.975 | 0.634 s |
| Budget | 52.5% | 187.375 | 0.792 s |
| Combined | 50.0% | 132.125 | 0.614 s |

### Key Findings
- Context optimization reduced mean token consumption by 28.6% while maintaining baseline exact-match accuracy.
- Combined optimization reduced mean token consumption by 25.8% and mean latency by 14.3%.
- Combined optimization introduced a 2.5 percentage-point reduction in exact-match accuracy.
- All 240 evaluation attempts completed without recorded request failures.
- Lower token consumption did not always result in better answer accuracy.

### Live Application Results
| Metric | Context Optimization | Combined Optimization |
|---|---:|---:|
| Baseline Tokens | 170 | 170 |
| Optimized Tokens | 123 | 138 |
| Token Savings | 27.6% | 18.8% |
| Estimated Cost Savings | 17.5% | 65.3% |

These results represent individual demonstration requests. Actual savings depend on the input, selected model, pricing configuration, and optimization strategy.

### Exact-Response Caching
Repeated identical requests were successfully served from the local cache with zero additional API calls and zero additional provider token consumption.


## Application Screenshots

### Homepage
The TokenFlow workspace provides configurable inference strategies, model selection, and interactive experimentation.

![Homepage](static/screenshots/homepage.jpeg)

### Context Optimization
Compare baseline and optimized responses after removing unnecessary context.

![Context Optimization](static/screenshots/context_optimization.jpeg)

### Context Optimization Performance
Measure token consumption, response latency, and estimated inference cost savings.

![Context Performance](static/screenshots/context_performance.jpeg)

### Adaptive Optimization
Combine multiple optimization strategies to improve inference efficiency and reduce estimated costs.

![Adaptive Optimization](static/screenshots/combined_optimization.jpeg)

### Experiments
Configure and explore individual inference optimization techniques.

![Experiments](static/screenshots/experiments.jpeg)

### Benchmarks
Review measured evaluation results across different inference strategies.

![Benchmarks](static/screenshots/benchmarks.jpeg)

### Run History
Inspect recorded inference metadata, model usage, token consumption, latency, and estimated costs.

![Run History](static/screenshots/run_history.jpeg)

### Inference Workflow
Visualize the baseline and optimized inference pipelines.

![Inference Workflow](static/screenshots/workflow.jpeg)


## Installation and Setup

### 1. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root.

```env
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
TOKENFLOW_RATES={"gpt-4.1-mini":{"input":0.40,"output":1.60},"gpt-4o-mini":{"input":0.15,"output":0.60}}
```

Anthropic credentials are optional when using OpenAI.

The configured rates represent USD per million tokens and should be updated according to the provider's applicable pricing.

### 4. Run the Notebooks

Execute the notebooks in numerical order to reproduce the data preparation, inference experiments, and benchmarking results.

### 5. Launch the Application

```bash
python app.py
```

Open the application at:

http://127.0.0.1:7860

Live inference requests incur API charges.

## Research References

- [LLMLingua](https://arxiv.org/abs/2310.05736)
- [RouteLLM](https://github.com/lm-sys/RouteLLM)
- [SQuAD Dataset](https://huggingface.co/datasets/rajpurkar/squad)
- [GSM8K Dataset](https://huggingface.co/datasets/openai/gsm8k)

The optimization techniques are inspired by existing research and implemented using lightweight, task-specific heuristics.

## Limitations

- Context compression may remove information required for accurate responses.
- Model routing uses predefined task categories rather than a learned routing model.
- Exact-match accuracy may penalize semantically correct answers with different formatting.
- The benchmark uses a limited evaluation dataset.
- Response caching is session-local.
- Playground responses are not automatically scored for answer quality.
- Cost calculations depend on configured pricing and do not model provider-specific cache discounts.
- Benchmark costs were unavailable during the recorded evaluation.

## Conclusion

TokenFlow demonstrates how API-level inference optimization can reduce unnecessary token consumption and estimated inference costs.

The evaluation highlights the importance of balancing efficiency with answer quality. Context optimization achieved the strongest token reduction while maintaining baseline exact-match accuracy in the recorded benchmark, while combined optimization demonstrated additional cost-saving potential through model routing.

The interactive application provides a practical environment for comparing inference strategies, analyzing performance, and understanding optimization trade-offs.

## Files for GitHub

| File / Directory | Description |
|---|---|
| `01_Data_Collection_and_Baseline.ipynb` | Dataset preparation and baseline inference |
| `02_Prompt_and_Context_Optimization.ipynb` | Prompt and context optimization |
| `03_Intelligent_Inference.ipynb` | Model routing, token budgeting and caching |
| `04_Evaluation_and_Benchmarking.ipynb` | Benchmark evaluation and performance analysis |
| `05_TokenFlow_Application.ipynb` | Application execution |
| `tokenflow/engine.py` | Core inference optimization engine |
| `tokenflow/evaluator.py` | Evaluation utilities |
| `app.py` | FastAPI application |
| `test_engine.py` | Engine tests |
| `data/` | Prepared evaluation examples |
| `evaluation/` | Recorded benchmark results and plots |
| `static/` | Application styling, workflow and screenshots |
| `requirements.txt` | Project dependencies |
| `.gitignore` | Git exclusion configuration |
| `README.md` | Project documentation |
