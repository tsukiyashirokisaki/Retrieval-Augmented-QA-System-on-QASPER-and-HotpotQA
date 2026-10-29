import ollama
import json

def chat(
    msg,
    system_prompt="You are a helpful assistant.",
    model="qwen3:8b",
    temperature=0.0,
    max_tokens=512,
):
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": msg},
        ],
        think=False,
        options={
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    )
    return response.message.content

def get_qasper_prediction(question_id, response, full_evidences):
    try:
        result = json.loads(response)
        prediction = {
            "question_id": question_id,
            "predicted_answer": result["predicted_answer"],
            "predicted_evidence": [full_evidences[i] for i in result["predicted_evidence"]],
        }
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        print(f"Failed to parse prediction for {question_id}: {e}")
        print(f"Response: {response!r}")

        prediction = {
            "question_id": question_id,
            "predicted_answer": "",
            "predicted_evidence": [],
        }

    return prediction

import json

def get_hotpot_prediction(question_id, response):
    try:
        result = json.loads(response)
        prediction = {
            "id": question_id,
            "answer": result["answer"],
            "sp": result["supporting_facts"]
        }

    except (json.JSONDecodeError, KeyError, TypeError) as e:
        print(f"Failed to parse prediction for {question_id}: {e}")
        prediction = {
            "id": question_id,
            "answer": "",
            "sp": []
        }

    return prediction    
