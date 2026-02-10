import os
import io
import json
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from werkzeug.utils import secure_filename
from PIL import Image

app = Flask(__name__)

# Konfigurasi Upload Folder
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load Model
MODEL_PATH = 'model_kain.h5'
INDICES_PATH = 'class_indices.json'
model = None
class_indices = {}

def load_prediction_model():
    global model, class_indices
    if os.path.exists(MODEL_PATH):
        try:
            # Karena MobileNetV2 mungkin ada fungsi custom, kita coba load dengan aman
            model = load_model(MODEL_PATH)
            print("Model berhasil dimuat.")
        except Exception as e:
            print(f"Error memuat model: {e}")
            model = None
    else:
        print("Model belum ditemukan, pastikan training sudah dilakukan.")

    if os.path.exists(INDICES_PATH):
        with open(INDICES_PATH, 'r') as f:
            indices_dict = json.load(f)
            # Balik: {'batik': 0} -> {0: 'Batik'}
            class_indices = {v: k.title() for k, v in indices_dict.items()}
            print(f"Class Indices Loaded: {class_indices}")
    else:
        print("PERINGATAN: File class_indices.json tidak ditemukan. Menggunakan default.")
        class_indices = {0: 'Batik', 1: 'Denim', 2: 'Polyester'} # Default mungkin salah
    
load_prediction_model()

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(img_path):
    if model is None:
        return "Model belum tersedia", 0.0

    # Load gambar
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Preprocessing PENTING: Harus SAMA PERSIS dengan saat training
    # Gunakan fungsi bawaan MobileNetV2 (-1 sd 1)
    img_array = preprocess_input(img_array)

    # Prediksi
    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    # Ambil label dari class_indices yang sudah dimuat
    predicted_label = class_indices.get(predicted_class_index, "Unknown")
    
    return predicted_label, confidence

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            label, confidence = predict_image(filepath)
            
            return render_template('result.html', 
                                   filename=filename, 
                                   label=label, 
                                   confidence=f"{confidence*100:.2f}%")
            
    return render_template('index.html')

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    from flask import send_from_directory
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
