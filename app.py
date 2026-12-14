"""Streamlit UI for NovaPay HR Policy Assistant."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from ingest import get_chroma_client, ingest_pdf
from rag import RAGTechnicalError, answer_with_details, warm_up_resources

load_dotenv()

SUGGESTED_QUESTIONS = [
    "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?",
    "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?",
    "What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?",
    "How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?",
    "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?",
]

st.set_page_config(
    page_title="NovaPay HR Policy Assistant",
    page_icon="📘",
    layout="wide",
)

# Corporate navy-blue and white theme
st.markdown(
    """
    <style>
        .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
        }
        .novapay-header {
            background-color: #0A2540;
            color: #FFFFFF;
            padding: 1.25rem 1.5rem;
            border-radius: 8px;
            margin-bottom: 1.25rem;
        }
        .novapay-header h1 {
            color: #FFFFFF;
            margin: 0;
            font-size: 1.75rem;
        }
        .novapay-header p {
            color: #CBD5E1;
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
        }
        .answer-box {
            background-color: #F8FAFC;
            border-left: 5px solid #0A2540;
            padding: 1rem 1.25rem;
            border-radius: 6px;
            margin: 0.75rem 0;
        }
        .not-found-box {
            background-color: #FEF2F2;
            border-left: 5px solid #B91C1C;
            padding: 1rem 1.25rem;
            border-radius: 6px;
            margin: 0.75rem 0;
            font-family: monospace;
            font-size: 1.05rem;
            color: #991B1B;
        }
        .source-pill {
            display: inline-block;
            background-color: #0A2540;
            color: #FFFFFF;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
            margin-right: 0.4rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="novapay-header">
        <h1>NovaPay HR Policy Assistant</h1>
        <p>Grounded answers from the NovaPay Global HR Manual (50 pages) — Compensation, ESOPs, Cafeteria, Travel & Leave</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Checking and initializing ChromaDB knowledge base...")
def initialize_knowledge_base() -> dict:
    status = ingest_pdf()
    warm_up_resources()
    return status


with st.sidebar:
    st.subheader("Knowledge Base Status")
    try:
        status_info = initialize_knowledge_base()
        db_dir = os.getenv("CHROMA_DB_DIR", "./chroma_db")
        collection_name = os.getenv("CHROMA_COLLECTION", "novapay_hr_policy")
        client = get_chroma_client(db_dir)
        collection = client.get_collection(name=collection_name)

        st.success("Database Ready")
        st.markdown(f"**Index Action:** `{status_info['status']}`")
        st.markdown(f"**Pages Processed:** `{status_info['total_pages']}`")
        st.markdown(f"**Indexed Chunks:** `{collection.count()}`")
        st.markdown(f"**Vector DB:** `ChromaDB ({Path(db_dir).name})`")
        st.markdown(f"**LLM Model:** `{os.getenv('LLM_MODEL', 'Not configured')}`")
    except Exception as exc:
        st.error(f"Database initialization error: {exc}")

    st.divider()
    st.caption("Strict Grounding Mode: Answers are generated solely from retrieved PDF evidence. Unsupported queries return `[not found]`.")

if "selected_question" not in st.session_state:
    st.session_state.selected_question = ""

st.subheader("Suggested Assessment Questions")
cols = st.columns(1)
for idx, q in enumerate(SUGGESTED_QUESTIONS, start=1):
    if st.button(f"Q{idx}: {q}", key=f"suggested_{idx}", use_container_width=True):
        st.session_state.selected_question = q

st.subheader("Ask a Policy Question")
question_input = st.text_input(
    "Enter your question about NovaPay HR policies:",
    value=st.session_state.selected_question,
    placeholder="e.g., What is the maximum daily hotel-lodging reimbursement limit for Tier-1 international cities?",
)

if st.button("Get Answer", type="primary"):
    if not question_input.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving policy evidence and generating grounded answer..."):
            try:
                result = answer_with_details(question_input.strip())
                ans = result["answer"]
                sources = result["sources"]

                st.subheader("Answer")
                if ans == "[not found]":
                    st.markdown('<div class="not-found-box">[not found]</div>', unsafe_allow_html=True)
                    st.caption("Sources: None (no supporting evidence found in the HR manual).")
                else:
                    st.markdown(f'<div class="answer-box">{ans}</div>', unsafe_allow_html=True)
                    if sources:
                        pills = "".join(f'<span class="source-pill">Page {p}</span>' for p in sources)
                        st.markdown(f"**Sources:** {pills}", unsafe_allow_html=True)
                    else:
                        st.markdown("**Sources:** None")

                with st.expander("View Verified Supporting Evidence & Retrieved Chunks"):
                    verified = result.get("verified_evidence", [])
                    if verified:
                        st.markdown("**Verified Supporting Quotes**")
                        for ev in verified:
                            st.info(f"**Page {ev['page']}** (`{ev['chunk_id']}`):\n\n\"{ev['quote']}\"")
                    else:
                        st.write("No verified supporting quotes.")

                    st.markdown("**Top Retrieved Chunks (Semantic + Lexical Reranked)**")
                    for chunk in result.get("retrieved_chunks", []):
                        st.markdown(
                            f"- **{chunk['chunk_id']}** (Page {chunk['page']} | "
                            f"combined={chunk['combined_score']}, semantic={chunk['semantic_score']}, lexical={chunk['lexical_score']})"
                        )
                        st.text(chunk["text"])

            except RAGTechnicalError as exc:
                st.error(f"Technical error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected application error: {exc}")

