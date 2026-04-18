import streamlit as st
import os
import requests
from ingestion import MultiModalIngestor
from rag_engine import RAGEngine
from PIL import Image
import json

st.set_page_config(page_title="Multi-Modal Doc Intel", layout="wide")

st.title("📄 Multi-Modal Document Intelligence RAG")
st.markdown("### DSAI 413 - Assignment 1")

# Sidebar
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Enter OpenRouter API Key", type="password")
    
    model_choice = st.selectbox("Select Model", ["google/gemini-2.0-flash-001", "google/gemini-pro-1.5", "anthropic/claude-3.5-sonnet"])
    
    source_option = st.radio("Select Document Source", ["Default (IMF UAE 2024)", "Upload PDF"])
    
    if source_option == "Default (IMF UAE 2024)":
        pdf_url = "https://www.imf.org/-/media/Files/Publications/CR/2024/English/1areea2024001-print-pdf.ashx"
        pdf_path = "data/imf_uae_2024.pdf"
        if not os.path.exists("data"): os.makedirs("data")
        if not os.path.exists(pdf_path):
            with st.spinner("Downloading default document..."):
                response = requests.get(pdf_url)
                with open(pdf_path, "wb") as f:
                    f.write(response.content)
            st.success("Downloaded!")
    else:
        uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
        if uploaded_file:
            pdf_path = f"data/{uploaded_file.name}"
            if not os.path.exists("data"): os.makedirs("data")
            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.read())
            st.success("File uploaded!")
        else:
            pdf_path = None

    if st.button("Process & Index Document") and pdf_path and api_key:
        with st.spinner("Extracting Multi-Modal content (Text, Tables, Images)..."):
            ingestor = MultiModalIngestor(api_key, model=model_choice)
            metadata = ingestor.process_pdf(pdf_path, "data/processed")
            
        with st.spinner("Indexing into Vector DB..."):
            engine = RAGEngine(api_key)
            engine.index_metadata(metadata)
            
        st.success("Indexing Complete!")
        st.session_state['indexed'] = True

# Main Chat Interface
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'indexed' in st.session_state:
    # Query input
    if prompt := st.chat_input("Ask a question about the document (e.g., 'What is the GDP growth forecast?')"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
            
        with st.chat_message("assistant"):
            engine = RAGEngine(api_key)
            results = engine.retrieve(prompt)
            
            answer, pages = engine.generate_answer(prompt, results, model=model_choice)
            st.markdown(answer)
            
            # Show citations with images
            if pages:
                st.markdown("---")
                st.markdown("**Citations (Page Visuals):**")
                cols = st.columns(len(pages[:3])) # Show top 3 pages
                for i, page_num in enumerate(pages[:3]):
                    with cols[i]:
                        img_path = f"data/processed/page_{page_num}.png"
                        if os.path.exists(img_path):
                            st.image(img_path, caption=f"Page {page_num}", use_container_width=True)
            
            st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.info("Please enter your API Key and click 'Process & Index Document' to start.")

# Display chat history
for message in st.session_state.messages[:-1]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
