import time

from app import rag
from app.config import TOP_K

# ------------------------------------------------------------
# Answer key: a question and the page that should be found.
# These are written for My_AI_Engineering_Handbook.pdf.
# CHECK each page number in your PDF before trusting the result.
# ------------------------------------------------------------
test_cases = [
    {"question": "What is Reciprocal Rank Fusion?", "page": "16"},
    {"question": "How does BM25 keyword search work?", "page": "16"},
    {"question": "What is tool calling?", "page": "10"},
    {"question": "Who executes the function in tool calling?", "page": "10"},
    {"question": "What should be checked before a tool queries a database?", "page": "11"},
    {"question": "What should a RAG app do for unanswerable questions?", "page": "17"},
    {"question": "What is a common mistake with variable names like promt?", "page": "8"},
    {"question": "Does an LLM automatically know a private PDF?", "page": "4"},
    {"question": "How should retries and backoff be handled for API errors?", "page": "7"},
]

# Questions the PDF cannot answer. The app should refuse.
out_of_scope = [
    "Who won the 2011 cricket world cup?",
    "What is the capital of France?",
]


def get_pages(docs):
    """Return the page numbers of the retrieved chunks."""
    pages = []
    for doc in docs:
        pages.append(doc.metadata.get("page_label", ""))
    return pages


doc_id = input("Enter the document_id to test: ").strip()

# Build the three retrievers
hybrid_retriever = rag.get_retriever(doc_id)   # this also builds the BM25 cache
bm25_retriever = rag.bm25_cache[doc_id]
vector_retriever = rag.vectorstore.as_retriever(
    search_kwargs={"k": TOP_K, "filter": {"doc_id": doc_id}}
)

hybrid_hits = 0
bm25_hits = 0
vector_hits = 0

print(f"\nRETRIEVAL TEST (top {TOP_K} chunks per question)\n")

for case in test_cases:
    question = case["question"]
    right_page = case["page"]

    hybrid_pages = get_pages(hybrid_retriever.invoke(question)[:TOP_K])
    bm25_pages = get_pages(bm25_retriever.invoke(question)[:TOP_K])
    vector_pages = get_pages(vector_retriever.invoke(question)[:TOP_K])

    hybrid_found = right_page in hybrid_pages
    bm25_found = right_page in bm25_pages
    vector_found = right_page in vector_pages

    if hybrid_found == True:
        hybrid_hits += 1
    if bm25_found == True:
        bm25_hits += 1
    if vector_found == True:
        vector_hits += 1

    print(question)
    print("  Expected page:", right_page)
    print("  Hybrid :", hybrid_pages, "->", "HIT" if hybrid_found else "MISS")
    print("  BM25   :", bm25_pages, "->", "HIT" if bm25_found else "MISS")
    print("  Vector :", vector_pages, "->", "HIT" if vector_found else "MISS")
    print()

    time.sleep(2)  # stay under the free-tier rate limit

total = len(test_cases)
print("HIT RATE")
print(f"  Hybrid : {hybrid_hits}/{total} = {hybrid_hits / total * 100:.0f}%")
print(f"  BM25   : {bm25_hits}/{total} = {bm25_hits / total * 100:.0f}%")
print(f"  Vector : {vector_hits}/{total} = {vector_hits / total * 100:.0f}%")

# ------------------------------------------------------------
# Refusal test: does the app say "not enough information"?
# ------------------------------------------------------------
print("\nREFUSAL TEST (out-of-scope questions)\n")

refused_count = 0

for question in out_of_scope:
    answer, sources = rag.ask(question, doc_id)
    refused = "don't have enough information" in answer.lower()

    if refused == True:
        refused_count += 1

    print(question)
    print("  Answer:", answer.strip()[:100])
    print("  Refused correctly:", refused)
    print()

    time.sleep(2)

print(f"Refusals: {refused_count}/{len(out_of_scope)}")