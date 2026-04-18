import chromadb
from chromadb.utils import embedding_functions
import openai
import os

class RAGEngine:
    def __init__(self, api_key, db_path="./chroma_db"):
        self.api_key = api_key
        # Use a local embedding model (default MiniLM-L6-v2)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name="document_intelligence",
            embedding_function=self.embedding_fn
        )

    def index_metadata(self, metadata):
        """Indexes the extracted metadata into ChromaDB."""
        ids = []
        documents = []
        metadatas = []
        
        for page in metadata:
            page_num = page['page_number']
            
            # Index Text
            text_content = page.get('text', "")
            if isinstance(text_content, list):
                text_content = "\n".join(text_content)
                
            if text_content:
                # Simple chunking: split by paragraphs for now
                chunks = text_content.split('\n\n')
                for i, chunk in enumerate(chunks):
                    if len(chunk.strip()) < 50: continue
                    ids.append(f"page_{page_num}_text_{i}")
                    documents.append(chunk)
                    metadatas.append({"page": page_num, "type": "text", "image_path": page['image_path']})
            
            # Index Tables
            for i, table in enumerate(page.get('tables', [])):
                if table:
                    ids.append(f"page_{page_num}_table_{i}")
                    documents.append(str(table))
                    metadatas.append({"page": page_num, "type": "table", "image_path": page['image_path']})
                
            # Index Image Descriptions
            for i, img_desc in enumerate(page.get('images', [])):
                if img_desc:
                    ids.append(f"page_{page_num}_image_{i}")
                    documents.append(str(img_desc))
                    metadatas.append({"page": page_num, "type": "image", "image_path": page['image_path']})
        
        if ids:
            self.collection.add(ids=ids, documents=documents, metadatas=metadatas)

    def retrieve(self, query, n_results=5):
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        return results

    def generate_answer(self, query, context_results, model="google/gemini-2.0-flash-001"):
        """Generates an answer based on retrieved context using OpenRouter."""
        client = openai.OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key,
        )
        
        context_str = ""
        seen_pages = set()
        
        for i in range(len(context_results['documents'][0])):
            doc = context_results['documents'][0][i]
            meta = context_results['metadatas'][0][i]
            context_str += f"\n[Source: Page {meta['page']}, Type: {meta['type']}]\n{doc}\n"
            seen_pages.add(meta['page'])
            
        prompt = f"""
        You are a Multi-Modal Document Intelligence Assistant. 
        Answer the following question based on the retrieved context. 
        The context includes text, tables, and descriptions of images/charts.
        Always cite the page numbers in your answer.
        
        Context:
        {context_str}
        
        Question: {query}
        """
        
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content, list(seen_pages)
