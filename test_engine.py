from tokenflow.engine import Engine, Result, route
from tokenflow.evaluator import score

def test_routing():
    assert route('general','strong','small') == 'strong'
    assert route('arithmetic','strong','small') == 'small'

def test_score():
    assert score('1,200',['1200'],'arithmetic') == 1
    assert score('The Paris',['Paris'],'extractive_qa') == 1

def test_cache_and_retry(monkeypatch):
    import tokenflow.engine as module
    monkeypatch.setattr(module,'count_tokens',lambda text:len(text.split()))
    calls=[]
    def fake(provider,model,prompt,system,budget):
        calls.append(budget)
        return Result('4',model,10,2,0,'length' if budget==256 else 'stop',cost=0.01)
    engine=Engine(fake)
    first=engine.run('2+2',task='arithmetic',mode='combined',use_cache=True)
    second=engine.run('2+2',task='arithmetic',mode='combined',use_cache=True)
    assert first['calls']==2 and first['input_tokens']==20
    assert second['cache_hit'] and second['input_tokens']==0
