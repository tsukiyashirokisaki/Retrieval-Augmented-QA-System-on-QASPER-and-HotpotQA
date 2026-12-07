import ollama
import json

def chat(
    msg,
    model="gemma4:e4b",
    system_prompt="You are a helpful assistant.",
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

def get_qasper_prediction(question_id, response, full_evidence):
    try:
        result = json.loads(response)
        if not isinstance(result, dict):
            raise ValueError("response must be a JSON object")
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        print(f"Failed to parse prediction for {question_id}: {e}")
        return {
            "question_id": question_id,
            "predicted_answer": "",
            "predicted_evidence": [],
            "evidence_parse_error": True,
        }

    answer = result.get("predicted_answer", "")
    if not isinstance(answer, str):
        answer = ""

    indices = result.get("predicted_evidence")
    evidence = []
    evidence_error = not isinstance(indices, list)
    if isinstance(indices, list):
        for index in indices:
            if isinstance(index, str) and index.isascii() and index.isdecimal():
                index = int(index)
            if type(index) is not int or not 0 <= index < len(full_evidence):
                evidence_error = True
                continue
            evidence.append(full_evidence[index])
    if evidence_error:
        print(f"Invalid evidence selection for {question_id}; preserved any valid answer and indices")
    return {
        "question_id": question_id,
        "predicted_answer": answer,
        "predicted_evidence": evidence,
        "evidence_parse_error": evidence_error,
    }

def get_hotpot_prediction(question_id, response, evidence_map=None):
    try:
        result = json.loads(response)
        selected = result.get("evidence_ids", [])
        if evidence_map is None:
            supporting_facts = result.get("supporting_facts", [])
        else:
            supporting_facts = []
            seen = set()
            for evidence_id in selected:
                if isinstance(evidence_id, bool) or not isinstance(evidence_id, int):
                    continue
                if 0 <= evidence_id < len(evidence_map):
                    title, sent_id, _sentence = evidence_map[evidence_id]
                    pair = [title, sent_id]
                    if tuple(pair) not in seen:
                        supporting_facts.append(pair)
                        seen.add(tuple(pair))
        prediction = {
            "id": question_id,
            "answer": result["answer"],
            "sp": supporting_facts
        }

    except (json.JSONDecodeError, KeyError, TypeError) as e:
        print(f"Failed to parse prediction for {question_id}: {e}")
        prediction = {
            "id": question_id,
            "answer": "",
            "sp": []
        }

    return prediction    
