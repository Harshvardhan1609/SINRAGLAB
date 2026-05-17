# SIN School of AI - Gemini RAG Streamlit Lab

This Streamlit app demonstrates Module 1 RAG fundamentals using the Gemini API from Google AI Studio.

## What It Shows

- Load a small product knowledge base.
- Convert products into document-style text.
- Chunk the documents.
- Create Gemini embeddings with `gemini-embedding-001`.
- Retrieve top-k chunks using cosine similarity.
- Build a strict RAG prompt.
- Generate a grounded answer with Gemini.
- Explain every step in English plus Hinglish.

## Setup

1. Create a Gemini API key in Google AI Studio.
2. Install dependencies:

```powershell
cd C:\Users\Kalki\Documents\MLVerse\streamlit_gemini_rag_app
pip install -r requirements.txt
```

3. Set your API key:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY_HERE"
```

You can also paste the key into the app sidebar for local testing.

## Run

```powershell
streamlit run app.py
```

## Suggested Student Queries

```text
Which headphones are best for blocking airplane noise under Rs. 35,000?
Compare Sony and Bose headphones for flights.
What is the best laptop for software development?
Which product is good for portable travel storage?
What is the weather today?
```

The last query should trigger the refusal pattern because the product knowledge base does not contain weather information.

## How the Pipeline Works

1. **Load:** Product data is treated as the knowledge base.
2. **Chunk:** Each product is split into retrievable text chunks.
3. **Embed:** Gemini turns each chunk into a vector.
4. **Retrieve:** The user query is embedded and compared with stored vectors.
5. **Augment:** Retrieved chunks are placed inside a strict prompt.
6. **Generate:** Gemini answers only from the retrieved context.
7. **Check:** Students verify grounding, relevancy, and fallback behavior.

## Notes for Instructors

- Keep `top-k` between 3 and 5 for cleaner context.
- Raise the similarity threshold to remove weak matches.
- Ask unanswerable questions to test hallucination control.
- Show retrieved chunks before showing the generated answer. This helps students debug RAG properly.

## Official Gemini References

- Gemini API quickstart: https://ai.google.dev/gemini-api/docs/quickstart
- Gemini API keys: https://ai.google.dev/gemini-api/docs/api-key
- Gemini embeddings: https://ai.google.dev/gemini-api/docs/embeddings
