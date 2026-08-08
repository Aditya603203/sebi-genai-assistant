import os
import streamlit as st

st.title("📋 SEBI Circular Assistant")
st.caption("Ask questions based on official SEBI circulars")

try:
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import PromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser

    st.write("✅ Libraries loaded")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    st.write("✅ Embeddings loaded")

    vectorstore = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    st.write("✅ Vectorstore loaded")

    llm = ChatGoogleGenerativeAI(
       model="gemini-2.0-flash",
        google_api_key=st.secrets["GOOGLE_API_KEY"],
        temperature=0
        ,
    )
    st.write("✅ Gemini loaded")

    prompt = PromptTemplate.from_template("""
    Use the following context to answer the question.
    If you don't know the answer, say you don't know.
    
    Context: {context}
    Question: {question}
    Answer:
    """)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, 
         "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    st.write("✅ QA Chain ready — ask a question below!")

    query = st.text_input("Ask a question:")
    if query:
        with st.spinner("Searching SEBI documents..."):
            result = chain.invoke(query)
            st.write("**Answer:**")
            st.write(result)

except Exception as e:
    st.error(f"❌ Error: {str(e)}")