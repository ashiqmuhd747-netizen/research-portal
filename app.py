from flask import Flask, render_template, request
import PyPDF2
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv(dotenv_path=".env")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    file = request.files['file']

    if file.filename == '':
        return "No file selected"

    pdf_reader = PyPDF2.PdfReader(file)
    text = ""

    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    # Limit text size for LLM
    text = text[:6000]

    # Handle scanned / empty PDFs
    if not text.strip():
        return render_template(
            "result.html",
            analysis=(
                "The uploaded PDF appears to be scanned or image-based. "
                "Text could not be extracted using standard PDF parsing. "
                "In a production system, OCR would be applied."
            )
        )

    # LLM prompt
    prompt = f"""
You are a financial research assistant.

Analyze the following earnings call or management commentary transcript and provide a structured output with these sections:

1. Overall Tone (Optimistic, Neutral, Cautious, Pessimistic)
2. Confidence Level (High, Medium, Low)
3. Key Positives (3-5 bullet points)
4. Key Concerns / Challenges (3-5 bullet points)
5. Forward Guidance (revenue, margin, capex outlook if mentioned)
6. Capacity Utilization Trends (if mentioned)
7. Growth Initiatives (2-3 initiatives if discussed)

Rules:
- Use only the information present in the transcript
- Do NOT hallucinate missing sections
- If a section is not mentioned, write "Not Mentioned"
- Keep output clean and professional

Transcript:
{text}
"""

    response = client.chat.completions.create(
        model="llama3-70b-8192",
        messages=[{"role": "user", "content": prompt}]
    )

    result = response.choices[0].message.content
    return render_template("result.html", analysis=result)


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

