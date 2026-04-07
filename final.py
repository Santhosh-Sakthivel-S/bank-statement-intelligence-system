import boto3
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import BedrockChat



BEDROCK_REGION = "us-east-1"
MODEL_ID = "anthropic.claude-3-sonnet-20240229-v1:0"



# STREAMLIT UI

st.set_page_config(page_title="Bank Statement – Date-wise RAG", layout="wide")
st.title("🏦 Bank Statement – Date-wise Transactions")

uploaded_file = st.file_uploader("Upload Bank Statement PDF", type=["pdf"])
query = st.text_input("Ask like: display March 8 transactions")

if not uploaded_file:
    st.info("📄 Upload a PDF to continue.")
    st.stop()



# SAVE PDF TEMPORARILY

with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
    tmp.write(uploaded_file.read())
    pdf_path = tmp.name



# LOAD PDF

loader = PyPDFLoader(pdf_path)
documents = loader.load()


# COLLECT ALL LINES

all_lines = []
for doc in documents:
    for line in doc.page_content.splitlines():
        line = line.strip()
        if line:
            all_lines.append(line)



# EXTRACT DATES FROM DOCUMENT (NO REGEX)

dates_in_doc = []
for line in all_lines:
    first_token = line.split()[0]
    if "-" in first_token and first_token.count("-") == 2:
        if first_token not in dates_in_doc:
            dates_in_doc.append(first_token)



# BUILD FAISS (FOR SUMMARY CONTEXT)

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = FAISS.from_documents(chunks, embeddings) #retriver 



# BEDROCK CHAT MODEL (SUMMARY ONLY)

bedrock = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)

llm = BedrockChat(
    client=bedrock,
    model_id=MODEL_ID,
    model_kwargs={"temperature": 0.0, "max_tokens": 300}
)



# HANDLE QUERY (DETERMINISTIC DATE MATCH)

if query:
    query_lower = query.lower()

    months = {
        "jan": "Jan", "january": "Jan",
        "feb": "Feb", "february": "Feb",
        "mar": "Mar", "march": "Mar",
        "apr": "Apr", "april": "Apr",
        "may": "May",
        "jun": "Jun", "june": "Jun",
        "jul": "Jul", "july": "Jul",
        "aug": "Aug", "august": "Aug",
        "sep": "Sep", "september": "Sep",
        "oct": "Oct", "october": "Oct",
        "nov": "Nov", "november": "Nov",
        "dec": "Dec", "december": "Dec"
    }

    detected_day = None
    detected_month = None

    for token in query_lower.split():
        if token.isdigit() and 1 <= int(token) <= 31:
            detected_day = token.zfill(2)

    for k, v in months.items():
        if k in query_lower:
            detected_month = v

    if not detected_day or not detected_month:
        st.error("❌ Could not detect day or month from query.")
        st.stop()

    detected_date = None
    for d in dates_in_doc:
        if d.startswith(f"{detected_day}-{detected_month}"):
            detected_date = d
            break

    if not detected_date:
        st.error("❌ Requested date not found in document.")
        st.stop()



    # FILTER DATE-WISE TRANSACTIONS

    rows = [line for line in all_lines if line.startswith(detected_date)]

    if not rows:
        st.warning("No transactions found for this date.")
        st.stop()



    # DISPLAY DATE-WISE TRANSACTIONS (FIXED OUTPUT)

    st.success(f"📅 Date: {detected_date}")
    st.write(f"### 🔢 Number of transactions: **{len(rows)}**")

    st.subheader("📄 Date-wise Transactions")

    particulars_list = []

    for i, r in enumerate(rows, start=1):
        parts = r.split()

        date = parts[0]
        particulars = " ".join(parts[1:-2])
        amount = parts[-2]
        balance = parts[-1]

        particulars_list.append(particulars)

        st.write(
            f"**{i}. Date:** {date}  \n"
            f"**Particulars:** {particulars}  \n"
            f"**Amount:** {amount}  \n"
            f"**Balance:** {balance}"
        )
        st.markdown("---")



    # FINAL SUMMARY (RAG + LLM)
import boto3
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import BedrockChat



BEDROCK_REGION = "us-east-1"
MODEL_ID = "anthropic.claude-3-sonnet-20240229-v1:0"



# STREAMLIT UI

st.set_page_config(page_title="Bank Statement – Date-wise RAG", layout="wide")
st.title("🏦 Bank Statement – Date-wise Transactions")

uploaded_file = st.file_uploader("Upload Bank Statement PDF", type=["pdf"])
query = st.text_input("Ask like: display March 8 transactions")

if not uploaded_file:
    st.info("📄 Upload a PDF to continue.")
    st.stop()



# SAVE PDF TEMPORARILY

with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
    tmp.write(uploaded_file.read())
    pdf_path = tmp.name



# LOAD PDF

loader = PyPDFLoader(pdf_path)
documents = loader.load()


# COLLECT ALL LINES

all_lines = []
for doc in documents:
    for line in doc.page_content.splitlines():
        line = line.strip()
        if line:
            all_lines.append(line)



# EXTRACT DATES FROM DOCUMENT (NO REGEX)

dates_in_doc = []
for line in all_lines:
    first_token = line.split()[0]
    if "-" in first_token and first_token.count("-") == 2:
        if first_token not in dates_in_doc:
            dates_in_doc.append(first_token)



# BUILD FAISS (FOR SUMMARY CONTEXT)

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = FAISS.from_documents(chunks, embeddings) #retriver 



# BEDROCK CHAT MODEL (SUMMARY ONLY)

bedrock = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)

llm = BedrockChat(
    client=bedrock,
    model_id=MODEL_ID,
    model_kwargs={"temperature": 0.0, "max_tokens": 300}
)



# HANDLE QUERY (DETERMINISTIC DATE MATCH)

if query:
    query_lower = query.lower()

    months = {
        "jan": "Jan", "january": "Jan",
        "feb": "Feb", "february": "Feb",
        "mar": "Mar", "march": "Mar",
        "apr": "Apr", "april": "Apr",
        "may": "May",
        "jun": "Jun", "june": "Jun",
        "jul": "Jul", "july": "Jul",
        "aug": "Aug", "august": "Aug",
        "sep": "Sep", "september": "Sep",
        "oct": "Oct", "october": "Oct",
        "nov": "Nov", "november": "Nov",
        "dec": "Dec", "december": "Dec"
    }

    detected_day = None
    detected_month = None

    for token in query_lower.split():
        if token.isdigit() and 1 <= int(token) <= 31:
            detected_day = token.zfill(2)

    for k, v in months.items():
        if k in query_lower:
            detected_month = v

    if not detected_day or not detected_month:
        st.error("❌ Could not detect day or month from query.")
        st.stop()

    detected_date = None
    for d in dates_in_doc:
        if d.startswith(f"{detected_day}-{detected_month}"):
            detected_date = d
            break

    if not detected_date:
        st.error("❌ Requested date not found in document.")
        st.stop()



    # FILTER DATE-WISE TRANSACTIONS

    rows = [line for line in all_lines if line.startswith(detected_date)]

    if not rows:
        st.warning("No transactions found for this date.")
        st.stop()



    # DISPLAY DATE-WISE TRANSACTIONS (FIXED OUTPUT)

    st.success(f"📅 Date: {detected_date}")
    st.write(f"### 🔢 Number of transactions: **{len(rows)}**")

    st.subheader("📄 Date-wise Transactions")

    particulars_list = []

    for i, r in enumerate(rows, start=1):
        parts = r.split()

        date = parts[0]
        particulars = " ".join(parts[1:-2])
        amount = parts[-2]
        balance = parts[-1]

        particulars_list.append(particulars)

        st.write(
            f"**{i}. Date:** {date}  \n"
            f"**Particulars:** {particulars}  \n"
            f"**Amount:** {amount}  \n"
            f"**Balance:** {balance}"
        )
        st.markdown("---")



    # FINAL SUMMARY (RAG + LLM)

    summary_prompt = f"""
On {detected_date}, there were {len(rows)} bank transactions.

Transaction particulars:
{chr(10).join(particulars_list)}

Write a concise 4–5 line summary describing the activity on this day.
"""

    summary = llm.invoke(summary_prompt).content

    st.subheader("🧠 Final Summary")
    st.write(summary)





#PDF → Chunk → Embed → FAISS → Retrieve → Constrain → Generate → Display
    summary_prompt = f"""
On {detected_date}, there were {len(rows)} bank transactions.

Transaction particulars:
{chr(10).join(particulars_list)}

Write a concise 4–5 line summary describing the activity on this day.
"""

    summary = llm.invoke(summary_prompt).content

    st.subheader("🧠 Final Summary")
    st.write(summary)





