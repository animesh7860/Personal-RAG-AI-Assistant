import streamlit as st
from streamlit_mic_recorder import mic_recorder
import io
import whisper
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

INDEX_DIR = "faiss_index"

LOGO_SVG = """
<svg width="32" height="32" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">
  <circle cx="16" cy="16" r="15" fill="#2D6A4F"/>
  <path d="M16 6 L18.2 13.8 L26 16 L18.2 18.2 L16 26 L13.8 18.2 L6 16 L13.8 13.8 Z" fill="#F1FAEE"/>
</svg>
"""
st.set_page_config(page_title="RAG Assistant", page_icon="💬", layout="centered")

st.markdown("""
<style>
    #MainMenu, footer, header {visibility: hidden;}
    .block-container {padding-top: 2rem; max-width: 720px;}

    .stChatInput textarea, .stChatInput input {
        border-radius: 24px !important;
        border: 1px solid rgba(0,0,0,0.12) !important;
        padding: 10px 16px !important;
    }

    div[data-testid="stChatMessage"] {
        background: transparent !important;
        padding: 8px 0 !important;
    }

    button[kind="secondary"] {
        border-radius: 20px !important;
        border: 1px solid rgba(0,0,0,0.12) !important;
        padding: 4px 14px !important;
        font-size: 13px !important;
        background: transparent !important;
    }

    .stColumns { gap: 6px !important; }

    h1 { font-size: 22px !important; font-weight: 600 !important; }
</style>
""", unsafe_allow_html=True)
with st.sidebar:
    if st.button("＋  New chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_audio_id = None
        st.rerun()

    st.markdown("<div style='margin: 1rem 0; border-top: 1px solid rgba(0,0,0,0.1);'></div>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 13px; color: gray; margin-bottom: 4px;'>Documents loaded</p>", unsafe_allow_html=True)

    import os
    if os.path.exists("data"):
        for f in os.listdir("data"):
            if f.endswith(".pdf"):
                st.markdown(f"<p style='font-size: 13px; margin: 2px 0;'>📄 {f}</p>", unsafe_allow_html=True)
import base64
logo_b64 = base64.b64encode(LOGO_SVG.encode()).decode()

st.markdown(f"""
<div style="display: flex; align-items: center; gap: 10px; margin-bottom: 4px;">
    <img src="data:image/svg+xml;base64,{logo_b64}" width="32" height="32"/>
    <span style="font-size: 22px; font-weight: 600;">Sahayak</span>
</div>
""", unsafe_allow_html=True)
st.caption("Ask about your documents — answers in your own language, spoken aloud.")

@st.cache_resource
def load_chain():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = OllamaLLM(model="mistral")

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Always reply in the same language the user's message is written in, whatever that language is "
         "(English, Hindi, Gujarati, or any other). Match their language exactly — do not switch to a different one.\n\n"
         "You are a friendly, natural conversational assistant. Talk like a real person having a normal conversation — "
         "casual, warm, and direct. Do not sound robotic or overly formal.\n\n"
         "If the person is just greeting you, making small talk, or asking something casual (like 'hi', 'how are you', 'thanks'), "
         "just respond naturally and briefly, like a person would. Do NOT bring up documents, context, or RAG concepts unless they actually ask about them.\n\n"
         "If the person asks a real question that relates to the reference material below, use it to answer accurately, "
         "but explain it in your own natural words — don't say phrases like 'based on the provided context'.\n\n"
         "If the question has nothing to do with the reference material, just answer it normally from your own knowledge, "
         "the same way you'd casually explain anything else.\n\n"
         "Reference material (only use if relevant): {context}"),
        ("human", "{input}"),
    ])

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, combine_docs_chain)

@st.cache_resource
def load_whisper():
    return whisper.load_model("small")

def transcribe_audio(audio_bytes):
    from pydub import AudioSegment

    webm_audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
    wav_path = "temp_audio.wav"
    webm_audio.export(wav_path, format="wav")

    model = load_whisper()
    result = model.transcribe(wav_path)
    return result["text"].strip()

rag_chain = load_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

col1, col2, col3 = st.columns([6, 1, 1])
with col1:
    typed_query = st.chat_input("Ask anything...")
with col2:
    audio = mic_recorder(start_prompt="🎙", stop_prompt="■", key="recorder")
with col3:
    if st.button("✕"):
        st.components.v1.html(
            "<script>window.speechSynthesis.cancel();</script>",
            height=0,
        )

if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None

query = typed_query
if audio and audio.get("bytes") and audio.get("id") != st.session_state.last_audio_id:
    st.session_state.last_audio_id = audio.get("id")
    transcribed = transcribe_audio(audio["bytes"])
    if transcribed:
        st.info(f"Heard: \"{transcribed}\"")
        stop_phrases = ["stop", "stop talking", "shut up", "be quiet", "pause"]
        if transcribed.strip().lower() in stop_phrases:
            st.components.v1.html(
                "<script>window.speechSynthesis.cancel();</script>",
                height=0,
            )
            st.info("Stopped speaking.")
            query = None
        else:
            query = transcribed

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = rag_chain.invoke({"input": query})
            answer = result["answer"]
            sources = sorted(set(doc.metadata.get("source", "unknown") for doc in result["context"]))

            st.markdown(answer)
            safe_answer = answer.replace("`", "").replace('"', "'").replace("\n", " ")
            st.components.v1.html(f"""
                <script>
                    var msg = new SpeechSynthesisUtterance("{safe_answer}");
                    window.speechSynthesis.speak(msg);
                </script>
            """, height=0)
            with st.expander("Sources"):
                for s in sources:
                    st.write(f"- {s}")

    st.session_state.messages.append({"role": "assistant", "content": answer})