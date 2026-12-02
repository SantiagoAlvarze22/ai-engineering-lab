import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(override=True)
client = genai.Client()
model = os.environ["GEMINI_MODEL"]


def describe_image(path: str) -> str:
    """Send an image plus an instruction and return the model's description."""
    image_bytes = Path(path).read_bytes()  # No interpretation of the file, just bytes
    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type="image/png",  # tells the model what kind of file it is
    )

    response = client.models.generate_content(
        model=model,
        contents=[
            image_part,
            "Describe this image in 3 short bullet points",
        ],  # Image + text together
        config=types.GenerateContentConfig(temperature=0.4),
    )
    return response.text.strip()


if __name__ == "__main__":
    print(describe_image("week1/images/image1.png"))
