from flask import Flask, request, jsonify, render_template, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np
import os
import uuid

app = Flask(__name__)

# Load the saved model
model = load_model("bee_classifier_model.h5")

# Create a directory to temporarily store uploaded images
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route('/')
def index():
    return render_template('index.html')  # Ensure index.html exists in the "templates" folder

@app.route('/predict', methods=['POST'])
def predict():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part in the request"})

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No selected file"})

    if file:
        # Save the file to a temporary path
        filename = f"{uuid.uuid4()}.png"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # Preprocess the image for prediction
        image = Image.open(filepath)
        image = image.resize((224, 224))
        image = img_to_array(image) / 255.0
        image = np.expand_dims(image, axis=0)

        # Perform prediction
        prediction = model.predict(image)
        bee_type = "Queen Bee" if prediction[0][0] > 0.5 else "Worker Bee"
        confidence = prediction[0][0] if prediction[0][0] > 0.5 else 1 - prediction[0][0]

        # Send the result back
        return jsonify({
            "success": True,
            "prediction": bee_type,
            "confidence": round(confidence * 100, 1),  # Fixed the confidence calculation
            "image_path": f"/uploads/{filename}"  # Return image path relative to the server
        })

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    app.run(debug=True)
