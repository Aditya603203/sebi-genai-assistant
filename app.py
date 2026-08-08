import os
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.title("📋 SEBI & Financial Regulatory Assistant")
st.caption("Powered by SEBI documents + Live Web Search")

try:
    # Load vectorstore
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Load Gemini
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=st.secrets["GOOGLE_API_KEY"],
        temperature=0
    )

    # Web search
    from ddgs import DDGS

    def web_search(query):
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=5)
            return "\n\n".join([
                f"Title: {r['title']}\n{r['body']}"
                for r in results
            ])

    prompt = PromptTemplate.from_template("""
    You are a helpful financial regulatory assistant.
    
    Use the following SEBI document context AND web search 
    results to answer the question comprehensively.
    
    SEBI Documents Context:
    {context}
    
    Web Search Results:
    {web_results}
    
    Question: {question}
    
    Give a clear, accurate and helpful answer:
    """)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    st.write("✅ Ready — ask me anything!")

    # Search mode toggle
    search_mode = st.radio(
        "Search mode:",
        ["SEBI Documents only",
         "Web Search only",
         "Both (Recommended)"]
    )

    query = st.text_input("Ask anything:")

    if query:
        with st.spinner("Searching..."):

            # Get context based on mode
            if search_mode == "SEBI Documents only":
                docs = retriever.invoke(query)
                context = format_docs(docs)
                web_results = "Not used"

            elif search_mode == "Web Search only":
                context = "Not used"
                web_results = web_search(query)

            else:
                docs = retriever.invoke(query)
                context = format_docs(docs)
                web_results = web_search(query)

            # Generate answer
            chain = prompt | llm | StrOutputParser()
            result = chain.invoke({
                "context": context,
                "web_results": web_results,
                "question": query
            })

            st.write("**Answer:**")
            st.write(result)

            if search_mode != "Web Search only":
                st.write("**Source documents:**")
                for doc in retriever.invoke(query):
                    st.write(f"📄 {doc.metadata['source']}")

except Exception as e:
    st.error(f"❌ Error: {str(e)}")