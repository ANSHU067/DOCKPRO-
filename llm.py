import os

from groq import Groq


def make_client(api_key: str = None):
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        return None
    return Groq(api_key=key)


def stream_answer(
    client,
    model: str,
    messages: list,
    temperature: float,
    max_tokens: int,
):
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )

    for chunk in stream:
        piece = chunk.choices[0].delta.content
        if piece:
            yield piece


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    client = make_client()

    if client is None:
        print("No GROQ_API_KEY found.")
    else:
        messages = [
            {
                "role": "user",
                "content": "Say 'llm.py works' and nothing else.",
            }
        ]

        print("Testing streaming:")
        for chunk in stream_answer(
            client,
            "llama-3.1-8b-instant",
            messages,
            0.0,
            20,
        ):
            print(chunk, end="", flush=True)
        print()