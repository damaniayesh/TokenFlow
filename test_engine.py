from tokenflow.engine import (
    Engine,
    Result,
    route,
    adaptive_compress,
    question_terms,
    reasoning_prompt
)

from tokenflow.evaluator import score
import tokenflow.engine as module


#Test model routing
def test_routing():
    assert route('general', 'strong', 'small') == 'strong'
    assert route('arithmetic', 'strong', 'small') == 'small'


#Test answer evaluation
def test_score():
    assert score('1,200', ['1200'], 'arithmetic') == 1
    assert score('The Paris', ['Paris'], 'extractive_qa') == 1


#Test response caching and truncation recovery
def test_cache_and_retry(monkeypatch):
    monkeypatch.setattr(
        module, 'count_tokens', lambda text: len(text.split())
    )

    calls = []

    def fake(provider, model, prompt, system, budget):
        calls.append(budget)

        return Result(
            '4',
            model,
            10,
            2,
            0,
            'length' if budget == 256 else 'stop',
            cost=0.01
        )

    engine = Engine(fake)

    first = engine.run(
        '2+2',
        task='arithmetic',
        mode='combined',
        use_cache=True
    )

    second = engine.run(
        '2+2',
        task='arithmetic',
        mode='combined',
        use_cache=True
    )

    assert first['calls'] == 2
    assert first['input_tokens'] == 20
    assert second['cache_hit']
    assert second['input_tokens'] == 0


#Test adaptive context compression
def test_adaptive_compression(monkeypatch):
    monkeypatch.setattr(
        module, 'count_tokens', lambda text: len(text.split())
    )

    question = "What is Mars? Return only the answer span."

    context = (
        "Mars is a planet. "
        "Other words concern distant oceans and trees. "
        "More unrelated sentences appear here."
    )

    compressed_context = adaptive_compress(question, context)

    assert len(compressed_context.split()) < len(context.split())
    assert "Mars is a planet." in compressed_context
    assert question_terms(question) == {"mars"}


#Test compression fallback
def test_compression_fallback(monkeypatch):
    question = "What is Mars?"

    context = "Mars is a planet. Other unrelated information."

    monkeypatch.setattr(
        module,
        "compress",
        lambda question, context, ratio: "Unrelated information."
    )

    compressed_context = adaptive_compress(question, context)

    assert compressed_context == context


#Test efficiency strategy
def test_efficiency_mode(monkeypatch):
    monkeypatch.setattr(
        module, 'count_tokens', lambda text: len(text.split())
    )

    prompts = []

    def fake(provider, model, prompt, system, budget):
        prompts.append(prompt)
        return Result('4', model, 10, 2, 0, 'stop')

    engine = Engine(fake)

    question = "What is Mars? Return only the answer span."

    context = (
        "Mars is a planet. "
        "Other words concern distant oceans and trees. "
        "More unrelated sentences appear here."
    )

    result = engine.run(
        question,
        context,
        task='extractive_qa',
        mode='efficiency'
    )

    assert result['mode'] == 'efficiency'
    assert result['context_after'] < result['context_before']
    assert result['calls'] == 1

    #Verify mathematical prompts remain unchanged
    question = "What is 2 + 2?"

    engine.run(
        question,
        task='arithmetic',
        mode='efficiency'
    )

    assert prompts[-1] == question


#Test accuracy strategy
def test_accuracy_mode(monkeypatch):
    monkeypatch.setattr(
        module, 'count_tokens', lambda text: len(text.split())
    )

    prompts = []

    def fake(provider, model, prompt, system, budget):
        prompts.append(prompt)
        return Result('Final answer: 4', model, 20, 5, 0, 'stop')

    engine = Engine(fake)

    question = "What is 2 + 2? Return only the final number."

    result = engine.run(
        question,
        task='arithmetic',
        mode='accuracy'
    )

    assert result['mode'] == 'accuracy'
    assert prompts[-1] == reasoning_prompt(question)
    assert "Show brief calculations." in prompts[-1]
    assert "Final answer:" in prompts[-1]
    assert "Return only the final number." not in prompts[-1]
    assert result['calls'] == 1


#Test single-call behavior of new strategies
def test_new_modes_single_call(monkeypatch):
    monkeypatch.setattr(
        module, 'count_tokens', lambda text: len(text.split())
    )

    def fake(provider, model, prompt, system, budget):
        return Result('4', model, 10, 2, 0, 'length')

    engine = Engine(fake)

    for mode in ['efficiency', 'accuracy']:
        result = engine.run(
            '2+2',
            task='arithmetic',
            mode=mode
        )

        assert result['calls'] == 1
        assert result['finish'] == 'length'

#Test calculator-assisted inference
def test_hybrid_arithmetic(monkeypatch):
    monkeypatch.setattr(
        "tokenflow.engine.count_tokens",
        lambda text: len(text.split())
    )

    def fake(provider, model, prompt, system, budget):
        return Result(
            "(18 * 12 - 72) / 2",
            model, 90, 9, 0, "stop"
        )

    engine = Engine(fake)

    result = engine.run(
        "Calculate the remaining bottles.",
        task="arithmetic",
        mode="hybrid"
    )

    assert result["text"] == "72"
    assert result["calls"] == 1
    assert result["fallback"] is False
    assert result["error"] == ""


#Test mathematical fallback
def test_hybrid_fallback(monkeypatch):
    monkeypatch.setattr(
        "tokenflow.engine.count_tokens",
        lambda text: len(text.split())
    )

    def fake(provider, model, prompt, system, budget):
        if "Python arithmetic expression" in prompt:
            return Result("Invalid expression", model, 10, 5, 0, "stop")

        return Result("72", model, 20, 10, 0, "stop")

    engine = Engine(fake)

    result = engine.run(
        "Calculate the answer.",
        task="arithmetic",
        mode="hybrid"
    )

    assert result["text"] == "72"
    assert result["fallback"] is True
    assert result["calls"] == 2
    assert result["input_tokens"] == 30
    assert result["output_tokens"] == 15


#Test adaptive context compression
def test_hybrid_qa(monkeypatch):
    monkeypatch.setattr(
        "tokenflow.engine.count_tokens",
        lambda text: len(text.split())
    )

    def fake(provider, model, prompt, system, budget):
        assert "Paris is in France." in prompt
        assert "minimal exact answer span" in prompt
        return Result("France", model, 20, 1, 0, "stop")

    engine = Engine(fake)

    result = engine.run(
        "Where is Paris?",
        context="Paris is in France. Birds can fly. Grass is green. Water is essential.",
        task="extractive_qa",
        mode="hybrid"
    )

    assert result["text"] == "France"
    assert result["context_after"] < result["context_before"]
    assert result["calls"] == 1


#Test general inference compatibility
def test_hybrid_general(monkeypatch):
    monkeypatch.setattr(
        "tokenflow.engine.count_tokens",
        lambda text: len(text.split())
    )

    def fake(provider, model, prompt, system, budget):
        return Result("Hello", model, 10, 1, 0, "stop")

    engine = Engine(fake)

    result = engine.run(
        "Say hello.",
        task="general",
        mode="hybrid"
    )

    assert result["text"] == "Hello"
    assert result["mode"] == "hybrid"
    assert result["calls"] == 1