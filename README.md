# Multi-Modal Document Intelligence RAG

This repository contains a Multi-Modal Retrieval-Augmented Generation (RAG) system for DSAI 413 - Assignment 1.

## Features
- **Multi-Modal Ingestion**: Parses text, tables (Markdown), and describes images/charts using Gemini 2.0 Flash Vision.
- **Unified Vector Index**: Stores chunks of text, tables, and image descriptions in ChromaDB.
- **Visual Citations**: Displays the actual page images where the information was retrieved.
- **Gemini-Powered QA**: Uses state-of-the-art multi-modal LLM for grounded answers.

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

3. **Usage**:
   - Enter your **Google API Key**.
   - Select the "Default" document (IMF UAE 2024) or upload your own.
   - Click **Process & Index**.
   - Ask questions like: *"What are the key fiscal policy recommendations?"* or *"Analyze the oil price projections in the charts."*

## Project Structure
- `app.py`: Streamlit User Interface.
- `ingestion.py`: Logic for multi-modal parsing.
- `rag_engine.py`: Vector storage and retrieval logic.
- `utils.py`: PDF/Image helper functions.
- `technical_report.md`: Detailed system documentation.
