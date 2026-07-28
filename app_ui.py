import streamlit as st

from rag_pipeline import RagPipeline

st.set_page_config(page_title="Local RAG Assistant")
st.title("Local RAG Assistant")
st.caption("Offline Q&A over local documents, powered by Microsoft Foundry Local.")


@st.cache_resource
def get_pipeline():
    pipeline = RagPipeline()
    pipeline.initialize()
    pipeline.ingest_documents()
    return pipeline


pipeline = get_pipeline()

question = st.text_input("Ask a question about the documents:")

if st.button("Ask") and question.strip():
    with st.spinner("Retrieving context and generating an answer..."):
        answer, matches = pipeline.answer_query(question)

    st.markdown("### Answer")
    st.write(answer)

    if matches:
        st.markdown("### Retrieved sources")
        for score, text, source in matches:
            with st.expander(f"{source} (similarity: {score:.3f})"):
                st.write(text)
