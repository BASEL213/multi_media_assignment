import os
import io
import pypdfium2 as pdfium
from PIL import Image
import base64

def pdf_to_images(pdf_path, scale=2):
    """Converts PDF pages to PIL Images."""
    pdf = pdfium.PdfDocument(pdf_path)
    images = []
    for i in range(len(pdf)):
        page = pdf[i]
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil()
        images.append(pil_image)
    return images

def encode_image(image):
    """Encodes a PIL image to base64 string."""
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def save_image(image, path):
    """Saves a PIL image to disk."""
    image.save(path)

def get_image_bytes(image):
    """Returns image bytes for Gemini API."""
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='PNG')
    return img_byte_arr.getvalue()
