from flask import Flask, render_template, request, jsonify
import requests
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

app = Flask(__name__)

model = SentenceTransformer('all-MiniLM-L6-v2')

documents = [
    "Our company provides AI solutions.",
    "The HR policy allows 20 days leave per year.",
    "Office working hours are 9 AM to 6 PM."
]

embeddings = model.encode(documents)
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

def query_llama(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }
    )
    return response.json()["response"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json["message"]

    query_vector = model.encode([user_input])
    D, I = index.search(np.array(query_vector), k=1)

    context = documents[I[0][0]]

    prompt = f"""
    Use the context to answer.
    Context: {context}
    Question: {user_input}
    Answer:
    """

    answer = query_llama(prompt)

    return jsonify({"response": answer})

if __name__ == "__main__":
    app.run(debug=True)
