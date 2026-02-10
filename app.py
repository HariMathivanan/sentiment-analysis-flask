from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load model & vectorizer
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['text']
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)[0]

    result = "Positive 😊" if prediction == 1 else "Negative 😞"
    return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
