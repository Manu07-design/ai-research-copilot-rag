import ollama

def generate_answer(query, docs):

    context = ""

    for d in docs:
        context += f"[{d['source']}]\n{d['text']}\n\n"

    prompt = f"""
You are a research assistant.

STRICT RULES:
- Answer ONLY using the context
- Do NOT make up information
- If answer not found, say "I don't know"
- Always include source citations

Context:
{context}

Question:
{query}

Answer:
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]