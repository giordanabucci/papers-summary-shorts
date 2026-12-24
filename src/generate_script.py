import os
from dotenv import load_dotenv
from google import genai


def generate_script(
    meta_path='workspace/paper_meta.txt',
    out_path='workspace/script.txt',
    model='gemini-2.5-flash',
):
    load_dotenv()
    api_key = (os.getenv('GEMINI_API_KEY') or '').strip()
    if not api_key:
        raise ValueError(
            'GEMINI_API_KEY não encontrada. Preencha a chave no arquivo .env antes de rodar.'
        )

    client = genai.Client(api_key=api_key)

    with open(meta_path, 'r', encoding='utf-8') as f:
        paper_content = f.read()[:18_000]

    prompt = f"""Você é um roteirista técnico especializado em vídeos curtos (YouTube Shorts) sobre Ciência da Computação.
Com base no artigo abaixo, escreva um roteiro de narração em inglês com duração de 45 a 55 segundos (cerca de 120 a 140 palavras).

Regras estritas:
1. Comece com um gancho direto nos primeiros 3 segundos (qual problema real foi resolvido ou qual resultado surpreendente).
2. Explique a ideia central do método sem jargão desnecessário, mas mantenha precisão técnica.
3. Cite exatamente uma métrica ou resultado principal presente no texto (não invente números).
4. Finalize com uma frase curta que convide à reflexão ou comentário.
5. Retorne APENAS o texto que será narrado, sem marcações de cena, emojis ou colchetes.

Artigo:
{paper_content}
"""

    response = client.models.generate_content(model=model, contents=prompt)
    script_text = response.text.strip()
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(script_text)

    print(f'Roteiro gerado em "{out_path}"')
    return script_text


if __name__ == '__main__':
    generate_script()
