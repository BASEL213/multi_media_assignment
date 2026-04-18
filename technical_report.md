# Technical Report: Multi-Modal Document Intelligence RAG
**Course**: DSAI 413 - Assignment 1  
**Objective**: Build a RAG system for complex multi-modal documents.

## 1. Architecture Overview
The system employs a **Hybrid Visual-Textual RAG** architecture. Instead of relying solely on traditional OCR, it leverages a Vision-Language Model (Gemini 2.0 Flash) to interpret page layouts, extract markdown tables, and describe complex charts/figures.

### Components:
- **Ingestion Pipeline**: Converts PDF pages to images. Gemini analyzes each image to extract structured JSON (Text, Markdown Tables, Image Descriptions).
- **Vector Indexing**: ChromaDB stores multi-modal chunks. Text embeddings are generated using Google's `text-embedding-004`.
- **Retrieval**: Semantic search retrieves relevant text, tables, and image descriptions.
- **Generation**: A grounded generation step uses the retrieved context to answer user queries with page-level citations and visual evidence.

## 2. Design Choices
- **Gemini 2.0 Flash**: Chosen for its superior multi-modal reasoning and speed. It allows the system to "understand" charts and tables in context rather than just reading raw numbers.
- **ChromaDB**: A lightweight, persistent vector database ideal for prototyping.
- **Streamlit**: Selected for its rapid deployment of interactive UIs, allowing for real-time visualization of retrieved page images.
- **Markdown Tables**: Tables are indexed as markdown strings, which preserves structural relationships for the LLM during generation.

## 3. Key Observations & Benchmarks
- **Extraction Accuracy**: Using Gemini Vision for table extraction significantly outperforms traditional libraries like `Camelot` or `Tabula`, especially on complex financial reports with merged cells.
- **Visual Citations**: Providing the actual page image alongside the answer increases user trust and allows for immediate verification of chart-based answers.
- **Scaling**: For larger documents, a hierarchical retrieval strategy (Retrieving pages first, then chunks) would be more efficient.

## 4. Conclusion
The implemented prototype successfully handles the "diversity" of real-world documents. By treating tables and images as first-class citizens in the vector space, the system provides accurate, citation-backed answers for complex queries that would baffle text-only systems.
