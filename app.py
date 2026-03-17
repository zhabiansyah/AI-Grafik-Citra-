import os
import cv2
import numpy as np
import subprocess
from datetime import datetime
from flask import Flask, render_template, request, url_for

app = Flask(__name__)

# Konfigurasi Folder
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# --- Filter untuk memperbaiki error jinja2 ---
@app.template_filter('date')
def jinja2_filter_date(value, format='%Y'):
    if value == 'now':
        return datetime.now().strftime(format)
    return value

# --- Logika Pengolahan Citra (PCD) ---
def apply_pcd_method(img, method):
    if method == "brightness":
        return cv2.convertScaleAbs(img, alpha=1, beta=50)
    elif method == "simple_contrast":
        return cv2.convertScaleAbs(img, alpha=1.5, beta=0)
    elif method == "contrast_stretching":
        return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    elif method == "negative":
        return 255 - img
    elif method == "biner":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, res = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        return res
    return img

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("image")
    method = request.form.get("method")

    if not file:
        return render_template("index.html", error="Pilih gambar terlebih dahulu!")

    # Simpan file asli
    filename = file.filename.replace(" ", "_")
    input_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(input_path)

    # Siapkan nama file hasil
    result_filename = f"result_{method}_{filename}"
    output_path = os.path.join(app.config["RESULT_FOLDER"], result_filename)

    # Pemrosesan
    if method == "realesrgan":
        script_path = os.path.join("Real-ESRGAN", "inference_realesrgan.py")
        subprocess.run([
            "python", script_path, "-n", "realesr-general-x4v3",
            "-i", input_path, "-o", app.config["RESULT_FOLDER"], "--fp32"
        ])
        
        # Cek nama file keluaran dari Real-ESRGAN
        name, _ = os.path.splitext(filename)
        for f in os.listdir(app.config["RESULT_FOLDER"]):
            if f.startswith(name) and "_out" in f:
                result_filename = f
                break
    else:
        # Jika metode OpenCV biasa
        img = cv2.imread(input_path)
        processed_img = apply_pcd_method(img, method)
        cv2.imwrite(output_path, processed_img)

    # --- PERBAIKAN ADA DI SINI ---
    # Memanggil nama file yang benar-benar ada
    return render_template(
        "index.html",
        uploaded=url_for("static", filename="uploads/" + filename),
        result=url_for("static", filename="results/" + result_filename)
    )

if __name__ == "__main__":
    app.run(debug=True)