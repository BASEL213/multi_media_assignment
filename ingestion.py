import os
import json
import openai
from utils import pdf_to_images, get_image_bytes, encode_image

class MultiModalIngestor:
    def __init__(self, api_key, model="google/gemini-2.0-flash-001"):
        self.client = openai.OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=120.0, # Increased timeout
        )
        self.model = model

    def extract_from_page(self, page_image):
        """Uses Gemini to extract structured info from a page image with retries."""
        # Downscale image if it's too large to prevent timeouts
        max_dim = 1024
        if max(page_image.size) > max_dim:
            page_image.thumbnail((max_dim, max_dim))
            
        prompt = """
        Analyze this document page and extract the following information:
        1. **Text**: Extract all relevant text content.
        2. **Tables**: Extract any tables and format them as Markdown.
        3. **Figures/Charts**: Describe any charts, graphs, or images in detail, including axes labels, trends, and key data points.
        
        Format the output as a JSON object with keys: "text", "tables" (list of strings), and "images" (list of descriptions).
        Return ONLY the JSON object.
        """
        
        base64_image = encode_image(page_image)
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{base64_image}"
                                    }
                                }
                            ]
                        }
                    ]
                )
                
                content = response.choices[0].message.content.strip()
                if content.startswith("```json"):
                    content = content[7:-3].strip()
                return json.loads(content)
                
            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    return {"text": f"Error after {max_retries} attempts: {str(e)}", "tables": [], "images": []}
                import time
                time.sleep(2) # Wait before retry

    def process_pdf(self, pdf_path, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        images = pdf_to_images(pdf_path)
        extracted_data = []
        
        for i, img in enumerate(images):
            print(f"Processing page {i+1}...")
            page_info = self.extract_from_page(img)
            page_info['page_number'] = i + 1
            
            # Save page image for visual retrieval
            img_path = os.path.join(output_dir, f"page_{i+1}.png")
            img.save(img_path)
            page_info['image_path'] = img_path
            
            extracted_data.append(page_info)
            
        # Save all metadata
        with open(os.path.join(output_dir, "metadata.json"), "w") as f:
            json.dump(extracted_data, f, indent=4)
            
        return extracted_data

if __name__ == "__main__":
    # Example usage
    API_KEY = os.getenv("GOOGLE_API_KEY")
    if API_KEY:
        ingestor = MultiModalIngestor(API_KEY)
        # ingestor.process_pdf("sample.pdf", "data/processed")
    else:
        print("Please set GOOGLE_API_KEY")
