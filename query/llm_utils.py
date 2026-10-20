import ollama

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
        options={
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    )
    return response.message.content