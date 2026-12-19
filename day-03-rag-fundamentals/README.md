# Day 3 • Retrieval-augmented generation

Ask questions about local AI engineering notes and check the answer against the cited file and chunk.

## PowerShell demo

Start in the repository root with the existing virtual environment. For a fresh environment install the root requirements with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

Keep GEMINI_API_KEY in the private root `.env`. The command below clears any previous PowerShell model override for this session so the shared GEMINI_MODEL setting takes effect. The fallback is gemini-3.5-flash-lite. Each request has a 60-second timeout and one attempt.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s day-03-rag-fundamentals -p test_rag.py
$env:GEMINI_MODEL = $null
.\.venv\Scripts\python.exe .\day-03-rag-fundamentals\main.py
```

Try these inputs one per line.

```text
Why do overlapping chunks help retrieval?
What does recall at k measure?
Who won yesterday's cricket match?
exit
```

Look for retrieval.txt and evaluation.txt respectively. The last question should produce an insufficient evidence message. Each question stands alone.

## Follow a question through the code

1. chunker.py reads UTF-8 .txt files directly under documents/. Each window contains up to 100 words and advances by 80. Chunk numbers start at one per file.
2. embeddings.py sends each chunk separately to [Gemini Embedding 2](https://ai.google.dev/gemini-api/docs/embeddings). A question uses a different prefix so the model can match it to an answering passage.
3. retriever.py divides the dot product by the product of vector lengths. It keeps the three highest cosine scores at or above 0.3. Tune this heuristic with known questions and unrelated examples.
4. agent.py skips generation without matches. Otherwise it sends JSON passages and the question under separate system instructions. It asks for a structured answer and supporting IDs, rejects unknown IDs and prints filenames and chunk numbers from local metadata.
5. main.py rebuilds the index on startup. Restart after editing the notes.

## Scope and troubleshooting

Live runs send document text and questions to Gemini and may incur charges. Use suitable public notes. Check the key, model access, connection and quota if requests fail. The sample corpus takes four embedding requests at startup, then one embedding and at most one generation per nonblank question.

The linear scan suits small collections. Similarity can miss evidence or retrieve unrelated passages. Instructions and ID validation cannot guarantee factual support or prevent every prompt injection. Review cited chunks before using answers.

test_rag.py uses unittest and mocks. Two tests intercept the pinned SDK's private transport before network access to check request construction and simulated response parsing. Revisit those mocks on SDK upgrades. Tests need no credentials and cannot verify live model availability.
