import os
import re
import boto3
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import BedrockChat


# =====================================================
# CONFIG
# =====================================================
BEDROCK_REGION = "us-east-1"
MODEL_ID = "anthropic.claude-3-sonnet-20240229-v1:0"


# =====================================================
# STREAMLIT UI
# =====================================================
st.set_page_config(page_title="Bank Statement RAG", layout="wide")
st.title("🏦 Bank Statement – Date-wise Transactions")

uploaded_file = st.file_uploader("Upload Bank Statement PDF", type=["pdf"])
query = st.text_input("Ask like: Show all transactions on March 8")


if not uploaded_file:
    st.info("📄 Upload a PDF to continue")
    st.stop()


# =====================================================
# SAVE PDF TEMPORARILY
# =====================================================
with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
    tmp.write(uploaded_file.read())
    pdf_path = tmp.name


# =====================================================
# LOAD PDF
# =====================================================
loader = PyPDFLoader(pdf_path)
documents = loader.load()


# =====================================================
# BUILD FAISS (FOR QUERY CONTEXT)
# =====================================================
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = FAISS.from_documents(chunks, embeddings)


# =====================================================
# EXTRACT TRANSACTIONS BY DATE
# =====================================================
DATE_PATTERN = r"\d{2}-[A-Za-z]{3}-\d{4}"

transactions_by_date = {}

for doc in documents:
    for line in doc.page_content.splitlines():
        m = re.search(DATE_PATTERN, line)
        if m:
            date = m.group()
            transactions_by_date.setdefault(date, []).append(line.strip())


available_dates = list(transactions_by_date.keys())


# =====================================================
# BEDROCK CHAT MODEL
# =====================================================
bedrock = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)

llm = BedrockChat(
    client=bedrock,
    model_id=MODEL_ID,
    model_kwargs={"temperature": 0.0, "max_tokens": 200}
)



# HANDLE QUERY (FIXED DATE RESOLUTION)

if query:
    
    docs = vector_db.similarity_search(query, k=5)   # retriver 
    context = "\n".join(d.page_content for d in docs)

    
    prompt = f"""
User question:
{query}

Available transaction dates in the document:
{available_dates}

Based on the question and the context below,
choose the ONE correct date from the list.
Return ONLY the date exactly as shown.
Do not explain.

Context:
{context}
"""

    detected_date = llm.invoke(prompt).content.strip()

    if detected_date not in available_dates:
        st.error("❌ Could not confidently determine the requested date.")
        st.stop()

    rows = transactions_by_date.get(detected_date, [])

    if not rows:
        st.warning("No transactions found for this date.")
        st.stop()

    # =====================================================
    # DISPLAY RESULTS
    # =====================================================
    st.success(f"📅 Showing ALL transactions on {detected_date}")
    st.write(f"### 🔢 Number of transactions: **{len(rows)}**")

    st.subheader("📄 Transactions")
    for r in rows:
        st.write(r)

    # =====================================================
    # FINAL SUMMARY (LLM)
    # =====================================================
    summary_prompt = f"""
On {detected_date}, the following bank transactions occurred:

{chr(10).join(rows)}

Write a concise 4–5 line summary describing the activity for this day.
"""

    summary = llm.invoke(summary_prompt).content

    st.markdown("---")
    st.subheader("🧠 Summary")
    st.write(summary)
