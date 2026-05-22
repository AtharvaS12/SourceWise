from ragas import evaluate
from ragas.metrics import context_recall, context_precision
from datasets import Dataset


def run_ragas(question, answer, contexts):
    if not contexts:
        return {"ragas": "No context available"}

    data = {
        "question": [question],
        "answer": [answer],
        "contexts": [contexts]
    }

    dataset = Dataset.from_dict(data)

    result = evaluate(
        dataset,
        metrics=[
            context_recall,
            context_precision
        ],
        llm=None   # ⭐ IMPORTANT
    )

    return result.to_pandas().to_dict(orient="records")[0]
