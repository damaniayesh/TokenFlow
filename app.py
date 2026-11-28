"""Serve the local TokenFlow research workspace and inference API."""
from pathlib import Path
import os
import sqlite3
import json
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from tokenflow.engine import Engine

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env', override=True)

print("Pricing configuration:", os.getenv("TOKENFLOW_RATES"))

app = FastAPI(title='TokenFlow')
app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')

class Request(BaseModel):
    question: str = Field(min_length=1, max_length=50000)
    context: str = Field(default='', max_length=200000)
    task: str = 'general'
    provider: str = 'openai'
    model: str = 'gpt-4.1-mini'
    small: str = 'gpt-4.1-nano'
    mode: str = 'combined'

# Store only execution metadata locally, never prompts or generated answers.
def database():
    (ROOT / 'data').mkdir(exist_ok=True)
    conn = sqlite3.connect(ROOT / 'data/history.sqlite3')
    conn.execute('CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, timestamp TEXT, metrics TEXT)')
    return conn

@app.get('/')
def home():
    return FileResponse(ROOT / 'static/index.html')

# Compare identical requests and retain actual provider usage.
@app.post('/api/compare')
def compare(req: Request):
    if not req.question.strip() or req.provider not in ('openai','anthropic') or req.task not in ('general','extractive_qa','arithmetic') or req.mode not in ('combined','context','concise','routing','budget'):
        raise HTTPException(400, 'Invalid inference configuration.')
    engine = Engine()
    args = (req.question, req.context, req.task, req.provider, req.model, req.small)
    try:
        baseline = engine.run(*args, mode='baseline')
        optimized = engine.run(*args, mode=req.mode)
    except Exception as exc:
        raise HTTPException(502, f'Inference failed ({type(exc).__name__}). Check API credentials and model IDs.') from None
    metrics = [{k:v for k,v in r.items() if k != 'text'} for r in (baseline, optimized)]
    with database() as conn:
        conn.execute('INSERT INTO runs(timestamp,metrics) VALUES (?,?)', (datetime.now(timezone.utc).isoformat(), json.dumps(metrics)))
    return {'baseline':baseline, 'optimized':optimized}

@app.get('/api/history')
def history():
    with database() as conn:
        rows = conn.execute('SELECT id,timestamp,metrics FROM runs ORDER BY id DESC LIMIT 100').fetchall()
    return [{'id':i,'timestamp':t,'metrics':json.loads(m)} for i,t,m in rows]

@app.get('/api/benchmarks')
def benchmarks():
    import pandas as pd
    files = sorted((ROOT/'evaluation').glob('*.csv'))
    return [{'name':p.name,'rows':json.loads(pd.read_csv(p).head(100).to_json(orient='records'))} for p in files]

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=7860)
