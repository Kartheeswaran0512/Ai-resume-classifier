# from flask import Flask, render_template, request
# import pickle
# import re
# import nltk
# from nltk.corpus import stopwords
# from nltk.stem import PorterStemmer

# # Load stopwords & stemmer
# nltk.download("stopwords")
# stop_words = set(stopwords.words("english"))
# ps = PorterStemmer()

# # Load trained model & vectorizer
# model = pickle.load(open("model.pkl", "rb"))
# vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# # Flask app
# app = Flask(__name__)

# # Clean text function (same as training)
# def clean_text(text):
#     text = str(text).lower()
#     text = re.sub(r"[^a-zA-Z]", " ", text)
#     words = text.split()
#     words = [ps.stem(w) for w in words if w not in stop_words]
#     return " ".join(words)

# # Routes
# @app.route("/", methods=["GET", "POST"])
# def index():
#     if request.method == "POST":
#         resume_text = request.form["resume_text"]
#         cleaned = clean_text(resume_text)
#         vec = vectorizer.transform([cleaned])
#         prediction = model.predict(vec)[0]
#         return render_template("index.html", prediction=prediction)
#     return render_template("index.html")

# if __name__ == "__main__":
#     app.run(debug=True)

from flask import Flask, request, render_template
import pdfplumber
import docx2txt
import os

app = Flask(__name__)

def extract_text_from_pdf(file_path):
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(file_path):
    return docx2txt.process(file_path)

@app.route("/", methods=["GET", "POST"])
def classify_resume():
    prediction = None
    resume_text = ""

    if request.method == "POST":
        # If text is pasted
        resume_text = request.form.get("resume_text", "")

        # If file uploaded
        if "resume_file" in request.files:
            file = request.files["resume_file"]
            if file and file.filename != "":
                filepath = os.path.join("uploads", file.filename)
                file.save(filepath)

                if file.filename.endswith(".pdf"):
                    resume_text = extract_text_from_pdf(filepath)
                elif file.filename.endswith(".docx"):
                    resume_text = extract_text_from_docx(filepath)

        # Dummy ML Prediction (replace with your model)
        if resume_text:
            if "python" in resume_text.lower():
                prediction = "Python Developer"
            elif "java" in resume_text.lower():
                prediction = "Java Developer"
            else:
                prediction = "General IT Role"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    os.makedirs("uploads", exist_ok=True)
    app.run(debug=True)

