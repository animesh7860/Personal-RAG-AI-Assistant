from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

INDEX_DIR = "faiss_index"

def main():
    print("Loading embeddings and index...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    print("Connecting to local Mistral model via Ollama...")
    llm = OllamaLLM(model="mistral")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use the given context to answer the question. If you don't know the answer, say you don't know. Context: {context}"),
        ("human", "{input}"),
    ])

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

    print("\nRAG assistant ready! Type 'exit' to quit.\n")
    while True:
        query = input("Ask a question: ")
        if query.lower() in ("exit", "quit"):
            break
        result = rag_chain.invoke({"input": query})
        print("\nAnswer:", result["answer"])
        print("\nSources:")
        for doc in result["context"]:
            print(" -", doc.metadata.get("source", "unknown"))
        print()

if __name__ == "__main__":
    main()