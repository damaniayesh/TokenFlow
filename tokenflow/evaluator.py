"""Load held-out public benchmark examples and evaluate paired inference runs."""
import re, string, json
from collections import Counter
from pathlib import Path
import pandas as pd

# Sample fixed subsets without training or tuning on the test examples.
def load_examples(size=20, seed=42):
    from datasets import load_dataset
    qa = load_dataset('rajpurkar/squad', split='validation').shuffle(seed=seed).select(range(size))
    math = load_dataset('openai/gsm8k','main',split='test').shuffle(seed=seed).select(range(size))
    return ([dict(id=x['id'],question=x['question']+' Return only the answer span.',context=x['context'],task='extractive_qa',references=x['answers']['text']) for x in qa] + [dict(id=f'math-{i}',question=x['question']+' Return only the final number.',context='',task='arithmetic',references=[x['answer'].split('####')[-1].strip()]) for i,x in enumerate(math)])

def normalize(s):
    s = s.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())

def score(answer, references, task):
    if task == 'arithmetic':
        from decimal import Decimal, InvalidOperation
        try:
            return float(Decimal(answer.strip().replace(',','')) == Decimal(references[0].replace(',','')))
        except InvalidOperation:
            return 0.
    return float(any(normalize(answer)==normalize(ref) for ref in references))

# Retain individual results, including failures, for paired comparisons.
def benchmark(engine, examples, modes=('baseline','context','concise','budget','routing','combined'), **config):
    rows = []
    for i, example in enumerate(examples):
        order = list(modes) if i%2==0 else list(reversed(modes))
        for mode in order:
            try:
                result = engine.run(example['question'],example['context'],example['task'],mode=mode,**config)
                result['correct'] = score(result['text'],example['references'],example['task'])
                result['error'] = ''
            except Exception as exc:
                result = dict(mode=mode,correct=0.,error=type(exc).__name__)
            rows.append(dict(id=example['id'],task=example['task'],**result))
    return pd.DataFrame(rows)

def summarize(df):
    valid = df[df.error==''].copy()
    if valid.empty:
        raise ValueError('No successful inference runs.')
    valid['total_tokens'] = valid.input_tokens+valid.output_tokens
    summary = df.groupby('mode').agg(accuracy=('correct','mean'),attempts=('id','count'),failures=('error',lambda s:s.ne('').sum()))
    return summary.join(valid.groupby('mode').agg(mean_tokens=('total_tokens','mean'),mean_latency=('latency','mean'),mean_cost=('cost','mean')))
