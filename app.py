"""Serve the TokenFlow research workspace and secure inference API."""

from pathlib import Path
import os
import sqlite3
import json
import secrets
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from tokenflow.engine import Engine


#Application configuration
ROOT = Path(__file__).resolve().parent

load_dotenv(ROOT / '.env')

app = FastAPI(title='TokenFlow')

app.mount(
    '/static',
    StaticFiles(directory=ROOT / 'static'),
    name='static'
)

security = HTTPBasic()


#Supported inference configurations
ALLOWED_MODELS = {'gpt-4.1-mini', 'gpt-4o-mini'}

ALLOWED_PROVIDERS = {'openai', 'anthropic'}

ALLOWED_TASKS = {
    'general',
    'extractive_qa',
    'arithmetic'
}

ALLOWED_MODES = {
    'combined',
    'context',
    'concise',
    'routing',
    'budget',
    'efficiency',
    'accuracy',
    'hybrid'
}


#Access authentication
def verify_access(
    credentials: HTTPBasicCredentials = Depends(security)
):
    password = os.getenv('TOKENFLOW_ACCESS_PASSWORD')

    if not password:
        raise HTTPException(
            503,
            'Inference access is not configured.'
        )

    valid_user = secrets.compare_digest(
        credentials.username.encode(),
        b'tokenflow'
    )

    valid_password = secrets.compare_digest(
        credentials.password.encode(),
        password.encode()
    )

    if not (valid_user and valid_password):
        raise HTTPException(
            status_code=401,
            detail='Invalid access credentials.',
            headers={'WWW-Authenticate': 'Basic'}
        )


#Inference request configuration
class Request(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

    context: str = Field(default='', max_length=20000)

    task: str = 'general'
    provider: str = 'openai'
    model: str = 'gpt-4.1-mini'
    small: str = 'gpt-4o-mini'
    mode: str = 'combined'


#Database configuration
def database():
    (ROOT / 'data').mkdir(exist_ok=True)

    conn = sqlite3.connect(
        ROOT / 'data/history.sqlite3'
    )

    conn.execute(
        'CREATE TABLE IF NOT EXISTS runs '
        '(id INTEGER PRIMARY KEY, timestamp TEXT, metrics TEXT)'
    )

    return conn


#Serve application homepage
@app.get('/')
def home():
    return FileResponse(ROOT / 'static/index.html')


#Validate inference configuration
def validate_request(req: Request):
    if (
        not req.question.strip()
        or req.provider not in ALLOWED_PROVIDERS
        or req.task not in ALLOWED_TASKS
        or req.mode not in ALLOWED_MODES
    ):
        raise HTTPException(
            400,
            'Invalid inference configuration.'
        )

    if os.getenv('TOKENFLOW_PUBLIC_DEPLOYMENT', '').lower() == 'true':
        if req.provider != 'openai':
            raise HTTPException(
                400,
                'Only OpenAI is enabled in this demo.'
            )

        if req.model not in ALLOWED_MODELS or req.small not in ALLOWED_MODELS:
            raise HTTPException(
                400,
                'Selected model is not supported.'
            )


#Compare baseline and optimized inference
@app.post(
    '/api/compare',
    dependencies=[Depends(verify_access)]
)
def compare(req: Request):
    validate_request(req)

    engine = Engine()

    args = (
        req.question,
        req.context,
        req.task,
        req.provider,
        req.model,
        req.small
    )

    try:
        baseline = engine.run(
            *args,
            mode='baseline'
        )

        optimized = engine.run(
            *args,
            mode=req.mode
        )

    except Exception as exc:
        raise HTTPException(
            502,
            f'Inference failed ({type(exc).__name__}). '
            'Check API credentials and model IDs.'
        ) from None

    #Store execution metrics without generated responses
    metrics = [
        {
            k: v for k, v in result.items()
            if k != 'text'
        }
        for result in (baseline, optimized)
    ]

    conn = database()

    try:
        with conn:
            conn.execute(
                'INSERT INTO runs(timestamp, metrics) VALUES (?, ?)',
                (
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(metrics)
                )
            )

    finally:
        conn.close()

    return {
        'baseline': baseline,
        'optimized': optimized
    }


#Retrieve execution history
@app.get(
    '/api/history',
    dependencies=[Depends(verify_access)]
)
def history():
    conn = database()

    try:
        rows = conn.execute(
            'SELECT id, timestamp, metrics FROM runs '
            'ORDER BY id DESC LIMIT 100'
        ).fetchall()

    finally:
        conn.close()

    return [
        {
            'id': i,
            'timestamp': t,
            'metrics': json.loads(m)
        }
        for i, t, m in rows
    ]


#Expose benchmark evaluation results
@app.get('/api/benchmarks')
def benchmarks():
    import pandas as pd

    evaluation_dir = ROOT / 'evaluation'
    final_dir = evaluation_dir / 'hybrid_v2_test200'

    final_files = {
        'Final Independent Performance Comparison':
            final_dir / 'performance_comparison.csv',

        'Paired Performance Analysis':
            final_dir / 'paired_comparison.csv',

        '95% Statistical Confidence Intervals':
            final_dir / 'confidence_intervals.csv'
    }

    results = []

    for name, path in final_files.items():
        if path.exists():
            df = pd.read_csv(path).rename(
                columns={'Unnamed: 0': 'task'}
            )

            results.append({
                'name': name,
                'rows': json.loads(
                    df.to_json(orient='records')
                )
            })

    #Preserve previous benchmark results
    for path in sorted(evaluation_dir.glob('*.csv')):
        results.append({
            'name': path.name,
            'rows': json.loads(
                pd.read_csv(path).head(100).to_json(
                    orient='records'
                )
            )
        })

    return results


#Retrieve benchmark performance charts
@app.get('/api/benchmark-chart/{filename}')
def benchmark_chart(filename: str):
    allowed = {
        'performance_comparison.png',
        'task_token_comparison.png'
    }

    if filename not in allowed:
        raise HTTPException(
            404,
            'Chart not found.'
        )

    path = (
        ROOT /
        'evaluation' /
        'efficiency_test100' /
        filename
    )

    if not path.is_file():
        raise HTTPException(
            404,
            'Chart not found.'
        )

    return FileResponse(
        path,
        media_type='image/png'
    )


#Local application execution
if __name__ == '__main__':
    import uvicorn

    uvicorn.run(
        app,
        host='127.0.0.1',
        port=7860
    )