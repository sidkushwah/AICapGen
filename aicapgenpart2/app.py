import os
import whisper
import spacy
from textblob import TextBlob
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Setup folders and limits
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load AI Models
print("Loading Whisper Speech-to-Text...")
model = whisper.load_model("base")

print("Loading Spacy NLP Dictionary...")
nlp = spacy.load("en_core_web_sm")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_media():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    # 1. Save the file temporarily
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        # 2. Extract Text (Whisper)
        result = model.transcribe(filepath)
        text = result['text'].strip()

        if not text:
            raise ValueError("No speech detected in this file.")

        # 3. NLP Analysis: Sentiment
        blob = TextBlob(text)
        score = blob.sentiment.polarity
        sentiment = "Positive 😊" if score > 0.1 else "Negative 😠" if score < -0.1 else "Neutral 😐"

        # 4. NLP Analysis: Keyword Extraction
        doc = nlp(text)
        keywords = list(set([ent.text for ent in doc.ents if len(ent.text) > 2]))[:5]

        # 5. NLP Analysis: Summarization
        sentences = text.split(". ")
        summary = ". ".join(sentences[:2]) + "." if len(sentences) > 0 else text

        # Clean up the video file
        os.remove(filepath)

        return jsonify({
            "transcript": text,
            "segments": result['segments'],
            "language": result['language'],
            "sentiment": sentiment,
            "keywords": keywords if keywords else ["None detected"],
            "summary": summary
        })
        
    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)