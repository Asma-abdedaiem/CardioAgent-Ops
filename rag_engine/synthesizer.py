
import os
import json
import fitz

from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

from rag_engine import config


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"

QUESTIONS_PER_PAGE = 3


# --------------------------------------------------
# 2. EXTRACT TEXT FROM ORIGINAL PDFS
# --------------------------------------------------

def extract_pdf_text(pdf_path):

    document = fitz.open(pdf_path)
    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text")

        if len(text.split()) < 80:
            continue

        pages.append({
            "page": page_number,
            "text": text
        })

    document.close()

    return pages


# --------------------------------------------------
# 3. GENERATE QUESTIONS USING GROQ
# --------------------------------------------------

def generate_questions(text, doc_id, page_number):

    prompt = f"""
You are creating an evaluation dataset for a RAG system
based on ESC clinical guidelines.

Generate exactly {QUESTIONS_PER_PAGE} different factual
questions using ONLY the provided text.

Requirements:
- Questions must be clear and self-contained.
- Include definition, explanation and factual questions.
- Answers must be directly supported by the text.
- Do not invent medical information.
- Avoid questions that require external knowledge.
- Avoid questions with trivial answers.

Return valid JSON in this format:

{{
    "questions": [
        {{
            "question": "...",
            "expected_answer": "..."
        }}
    ]
}}

Document: {doc_id}
Page: {page_number}

Source text:
{text}
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        response_format={"type": "json_object"}
    )

    result = response.choices[0].message.content

    return json.loads(result)["questions"]


# --------------------------------------------------
# 4. GENERATE EVALUATION DATASET
# --------------------------------------------------

def main():

    evaluation_questions = []

    for doc in config.DOCS:

        pdf_path = config.DOCS_DIR / doc["file"]

        print(f"\nProcessing: {doc['file']}")

        pages = extract_pdf_text(pdf_path)

        for page in pages:

            try:

                questions = generate_questions(
                    text=page["text"],
                    doc_id=doc["id"],
                    page_number=page["page"]
                )

                for question in questions:

                    evaluation_questions.append({
                        "question": question["question"],
                        "expected_answer": question["expected_answer"],
                        "doc_id": doc["id"],
                        "page": page["page"],
                        "reference_context": page["text"]
                    })

                print(
                    f"Page {page['page']}: "
                    f"{len(questions)} questions generated"
                )

            except Exception as e:

                print(
                    f"Error processing page {page['page']}: {e}"
                )

    # --------------------------------------------------
    # 5. SAVE DATASET
    # --------------------------------------------------

    output_path = (
        Path(__file__).parent / "evaluation_questions.json"
    )

    with open(output_path, "w", encoding="utf-8") as f:

        json.dump(
            evaluation_questions,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n--------------------------------")
    print(f"Generated: {len(evaluation_questions)} questions")
    print(f"Saved to: {output_path}")
    print("--------------------------------")


if __name__ == "__main__":
    main()
