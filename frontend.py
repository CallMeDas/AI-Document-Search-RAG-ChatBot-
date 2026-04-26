import streamlit as st
import requests

# FastAPI endpoint
API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(page_title="RAG Chatbot", layout="wide")

st.title("AI ChaBot (RAG))")

# Session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_input = st.chat_input("Ask something about the PDF...")

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    with st.chat_message("user"):
        st.markdown(user_input)

    # Send request to FastAPI
    try:
        response = requests.post(
            API_URL,
            json={"question": user_input}
        )

        answer = response.json()["answer"]

    except Exception as e:
        answer = f"Error: {e}"

    # Show assistant response
    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.markdown(answer)