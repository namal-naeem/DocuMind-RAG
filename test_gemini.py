
import os
from dotenv import load_dotenv
from google import genai

# Load API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API key not found")

# Connect to Gemini
client = genai.Client(api_key=api_key)

# Test text generation
try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Explain supervised learning in two sentences."
    )

    print("\nGemini is working!")
    print(response.text)

except Exception as e:
    print("\nAPI Error:")
    print(type(e).__name__)
    print(e)
