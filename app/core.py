"""
Secure Ultrasound Image Watermarking - Core Logic
(Tkinter-free version, safe to call from a web/API backend)
"""

from __future__ import annotations

import os
import time
import zlib
import sqlite3
import hashlib
from datetime import datetime

import cv2
import qrcode
import numpy as np
import pywt
import pandas as pd
import pydicom
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity as ssim
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from Crypto.Util.Padding import pad, unpad

try:
    from pypdf import PdfReader, PdfWriter
except ImportError:
    from PyPDF2 import PdfReader, PdfWriter


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

PASSWORD = "hasn23022005"
AES_KEY = hashlib.sha256(PASSWORD.encode()).digest()
DEFAULT_LOGIN_USER = "admin"
DEFAULT_LOGIN_PASSWORD = "admin123"


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def create_output_folder(output_dir):
    os.makedirs(output_dir, exist_ok=True)


def read_medical_image(image_path):
    extension = os.path.splitext(image_path)[1].lower()
    if extension == ".dcm":
        dicom = pydicom.dcmread(image_path)
        image = dicom.pixel_array
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        return image.astype(np.uint8)
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    return image


def compress_image(image_path, output_dir):
    image = cv2.imread(image_path)
    compressed_path = os.path.join(output_dir, "compressed_image.jpg")
    cv2.imwrite(compressed_path, image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return compressed_path


def file_compression_ratio(original_file, compressed_file):
    original_size = os.path.getsize(original_file)
    compressed_size = os.path.getsize(compressed_file)
    return original_size / max(compressed_size, 1)


# ---------------------------------------------------------------------------
# Hash / AES / QR
# ---------------------------------------------------------------------------

def generate_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def save_hash(hash_value, output_dir):
    hash_path = os.path.join(output_dir, "image_hash.txt")
    with open(hash_path, "w", encoding="utf-8") as file:
        file.write(hash_value)
    return hash_path


def encrypt_text(text):
    iv = get_random_bytes(16)
    cipher = AES.new(AES_KEY, AES.MODE_CBC, iv)
    encrypted = cipher.encrypt(pad(text.encode("utf-8"), AES.block_size))
    return iv + encrypted


def encrypt_watermark(secret_text):
    return encrypt_text(secret_text)


def save_encrypted_watermark(cipher_data, output_dir):
    path = os.path.join(output_dir, "encrypted_watermark.bin")
    with open(path, "wb") as file:
        file.write(cipher_data)
    return path


def generate_qr(owner, hash_value, output_dir):
    data = (
        f"Owner : {owner}\n"
        f"Hash : {hash_value}\n"
        f"Security : AES + SHA256 + LSB"
    )
    qr = qrcode.make(data)
    qr_path = os.path.join(output_dir, "authentication_qr.png")
    qr.save(qr_path)
    return qr_path


def create_qr_code(data, output_dir):
    qr = qrcode.QRCode(version=1, box_size=8, border=4)
    qr.add_data(data)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    qr_path = os.path.join(output_dir, "image_qr.png")
    img.save(qr_path)
    return qr_path


# ---------------------------------------------------------------------------
# Image processing
# ---------------------------------------------------------------------------

def histogram_equalization(gray_img):
    return cv2.equalizeHist(gray_img)


def clahe_enhancement(gray_img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_img)


def denoise_image(gray_img):
    gaussian = cv2.GaussianBlur(gray_img, (5, 5), 0)
    median = cv2.medianBlur(gray_img, 5)
    bilateral = cv2.bilateralFilter(gray_img, 9, 75, 75)
    return gaussian, median, bilateral


def sharpen_image(gray_img):
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(gray_img, -1, kernel)


def edge_detection(gray_img):
    sobel_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sobel_x, sobel_y)
    sobel = np.uint8(np.clip(np.absolute(sobel), 0, 255))
    canny = cv2.Canny(gray_img, 50, 150)
    return sobel, canny


def morphology_operations(gray_img):
    kernel = np.ones((3, 3), np.uint8)
    erosion = cv2.erode(gray_img, kernel, iterations=1)
    dilation = cv2.dilate(gray_img, kernel, iterations=1)
    opening = cv2.morphologyEx(gray_img, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(gray_img, cv2.MORPH_CLOSE, kernel)
    return erosion, dilation, opening, closing


def threshold_segmentation(gray_img):
    _, binary = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def save_processed_images(gray_img, output_dir):
    hist_eq = histogram_equalization(gray_img)
    clahe = clahe_enhancement(gray_img)
    gaussian, median, bilateral = denoise_image(gray_img)
    sharp = sharpen_image(gray_img)
    sobel, canny = edge_detection(gray_img)
    erosion, dilation, opening, closing = morphology_operations(gray_img)
    segmented = threshold_segmentation(gray_img)

    cv2.imwrite(os.path.join(output_dir, "histogram_equalization.png"), hist_eq)
    cv2.imwrite(os.path.join(output_dir, "clahe.png"), clahe)
    cv2.imwrite(os.path.join(output_dir, "gaussian_filter.png"), gaussian)
    cv2.imwrite(os.path.join(output_dir, "median_filter.png"), median)
    cv2.imwrite(os.path.join(output_dir, "bilateral_filter.png"), bilateral)
    cv2.imwrite(os.path.join(output_dir, "sharpened.png"), sharp)
    cv2.imwrite(os.path.join(output_dir, "sobel_edge.png"), sobel)
    cv2.imwrite(os.path.join(output_dir, "canny_edge.png"), canny)
    cv2.imwrite(os.path.join(output_dir, "erosion.png"), erosion)
    cv2.imwrite(os.path.join(output_dir, "dilation.png"), dilation)
    cv2.imwrite(os.path.join(output_dir, "opening.png"), opening)
    cv2.imwrite(os.path.join(output_dir, "closing.png"), closing)
    cv2.imwrite(os.path.join(output_dir, "segmentation.png"), segmented)


def apply_dwt(gray_img):
    ll, (lh, hl, hh) = pywt.dwt2(gray_img, "haar")
    return ll, lh, hl, hh


def save_dwt_images(gray_img, output_dir):
    bands = dict(zip(("dwt_LL.png", "dwt_LH.png", "dwt_HL.png", "dwt_HH.png"), apply_dwt(gray_img)))
    graph_paths = []
    for name, img in bands.items():
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        path = os.path.join(output_dir, name)
        cv2.imwrite(path, img)
        graph_paths.append(path)
    return graph_paths


# ---------------------------------------------------------------------------
# Watermarking
# ---------------------------------------------------------------------------

def add_invisible_watermark(image, secret_text):
    watermarked = image.copy()
    secret_bytes = secret_text.encode("utf-8")
    binary_secret = "".join(format(byte, "08b") for byte in secret_bytes)
    blue = watermarked[:, :, 0].flatten()
    capacity = blue.size - 32
    if len(binary_secret) > capacity:
        raise ValueError("Image is too small for watermark.")

    length_bits = format(len(secret_bytes), "032b")
    for i in range(32):
        blue[i] = (blue[i] & 0xFE) | int(length_bits[i])
    for i, bit in enumerate(binary_secret):
        blue[32 + i] = (blue[32 + i] & 0xFE) | int(bit)

    watermarked[:, :, 0] = blue.reshape(watermarked.shape[0], watermarked.shape[1])
    return watermarked


def extract_invisible_watermark(image):
    blue = image[:, :, 0].flatten()
    length_bits = "".join(str(blue[i] & 1) for i in range(32))
    length = int(length_bits, 2)
    if length < 0 or length > (blue.size - 32) // 8:
        raise ValueError("Invalid watermark length.")

    secret_bits = "".join(str(blue[32 + i] & 1) for i in range(length * 8))
    data = bytearray()
    for i in range(0, len(secret_bits), 8):
        data.append(int(secret_bits[i:i + 8], 2))
    return data.decode("utf-8", errors="replace")


def verify_watermark(image, password=None):
    expected = PASSWORD if password is None else password
    try:
        extracted = extract_invisible_watermark(image)
        return expected in extracted, extracted
    except Exception:
        return False, "Extraction Failed"


def add_visible_watermark(image, owner):
    overlay = image.copy()
    cv2.putText(
        overlay,
        f"Property of {owner}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return cv2.addWeighted(overlay, 0.4, image, 0.6, 0)


def save_watermark_information(owner, output_dir):
    info_path = os.path.join(output_dir, "watermark_information.txt")
    with open(info_path, "w", encoding="utf-8") as file:
        file.write("SECURE ULTRASOUND IMAGE WATERMARK\n\n")
        file.write(f"Owner      : {owner}\n")
        file.write("Technique  : LSB Watermarking\n")
        file.write("Visible WM : Yes\n")
        file.write("Invisible WM : Yes\n")
    return info_path


def detect_tampering(original_img, watermarked_img):
    original_hash = generate_hash(original_img)
    watermarked_hash = generate_hash(watermarked_img)
    if original_hash == watermarked_hash:
        status = "No Tampering Detected"
    else:
        status = "Image Modified / Watermark Embedded"
    return status, original_hash, watermarked_hash


def save_authentication_report(output_dir, watermark_status, extracted_text, tamper_status, original_hash, final_hash):
    report = os.path.join(output_dir, "Authentication_Report.txt")
    with open(report, "w", encoding="utf-8") as f:
        f.write("=====================================\n")
        f.write(" ULTRASOUND IMAGE AUTHENTICATION\n")
        f.write("=====================================\n\n")
        f.write(f"Watermark Verified : {watermark_status}\n\n")
        f.write(f"Extracted Data :\n{extracted_text}\n\n")
        f.write(f"Tamper Status : {tamper_status}\n\n")
        f.write(f"Original SHA-256 :\n{original_hash}\n\n")
        f.write(f"Current SHA-256 :\n{final_hash}\n")
    return report


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------

def _fmt_metric(value):
    if value == float("inf"):
        return "inf"
    return f"{value:.6f}"


def calculate_metrics(original, watermarked):
    original = original.astype(np.float64)
    watermarked = watermarked.astype(np.float64)
    mse = np.mean((original - watermarked) ** 2)
    psnr = float("inf") if mse == 0 else 10 * np.log10((255 ** 2) / mse)

    signal_power = np.sum(original ** 2)
    noise_power = np.sum((original - watermarked) ** 2)
    snr = float("inf") if noise_power == 0 else 10 * np.log10(signal_power / noise_power)

    if original.ndim == 3:
        gray_original = cv2.cvtColor(original.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        gray_watermarked = cv2.cvtColor(watermarked.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    else:
        gray_original = original.astype(np.uint8)
        gray_watermarked = watermarked.astype(np.uint8)

    ssim_value = ssim(gray_original, gray_watermarked, data_range=255)
    return mse, snr, psnr, ssim_value


def calculate_entropy(gray_img):
    histogram = cv2.calcHist([gray_img], [0], None, [256], [0, 256]).ravel()
    histogram = histogram / max(histogram.sum(), 1)
    histogram = histogram[histogram > 0]
    return float(-np.sum(histogram * np.log2(histogram)))


def image_statistics(gray_img):
    return {
        "Mean": float(np.mean(gray_img)),
        "Variance": float(np.var(gray_img)),
        "Standard Deviation": float(np.std(gray_img)),
        "Minimum": float(np.min(gray_img)),
        "Maximum": float(np.max(gray_img)),
        "Entropy": calculate_entropy(gray_img),
    }


def estimate_noise(gray_img):
    blurred = cv2.GaussianBlur(gray_img, (3, 3), 0)
    noise = gray_img.astype(np.float32) - blurred.astype(np.float32)
    return float(np.std(noise))


def calculate_ber(original, watermarked):
    original_u8 = np.asarray(original, dtype=np.uint8).ravel()
    watermarked_u8 = np.asarray(watermarked, dtype=np.uint8).ravel()
    n = min(original_u8.size, watermarked_u8.size)
    original_bits = np.unpackbits(original_u8[:n])
    watermarked_bits = np.unpackbits(watermarked_u8[:n])
    errors = np.sum(original_bits != watermarked_bits)
    return float(errors / max(len(original_bits), 1))


def normalized_correlation(original, watermarked):
    original = original.astype(np.float64)
    watermarked = watermarked.astype(np.float64)
    numerator = np.sum(original * watermarked)
    denominator = np.sqrt(np.sum(original ** 2) * np.sum(watermarked ** 2))
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def processing_time(start_time):
    return time.time() - start_time


def save_analysis_report(metrics, statistics, noise, output_dir):
    report_path = os.path.join(output_dir, "analysis_report.txt")
    mse, snr, psnr, ssim_value = metrics
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("ULTRASOUND IMAGE ANALYSIS REPORT\n\n")
        file.write(f"MSE  : {_fmt_metric(mse)}\n")
        file.write(f"SNR  : {_fmt_metric(snr)} dB\n")
        file.write(f"PSNR : {_fmt_metric(psnr)} dB\n")
        file.write(f"SSIM : {_fmt_metric(ssim_value)}\n\n")
        file.write("IMAGE STATISTICS\n\n")
        for key, value in statistics.items():
            file.write(f"{key} : {value:.4f}\n")
        file.write(f"\nEstimated Noise : {noise:.4f}")
    return report_path


def save_performance_report(output_dir, metrics, ber, nc, processing_time_value, compression):
    mse, snr, psnr, ssim_value = metrics
    report = os.path.join(output_dir, "Performance_Report.txt")
    with open(report, "w", encoding="utf-8") as f:
        f.write("=====================================\n")
        f.write("ADVANCED PERFORMANCE REPORT\n")
        f.write("=====================================\n\n")
        f.write(f"MSE   : {_fmt_metric(mse)}\n")
        f.write(f"SNR   : {_fmt_metric(snr)} dB\n")
        f.write(f"PSNR  : {_fmt_metric(psnr)} dB\n")
        f.write(f"SSIM  : {_fmt_metric(ssim_value)}\n\n")
        f.write(f"BER   : {ber:.8f}\n")
        f.write(f"NC    : {nc:.6f}\n")
        f.write(f"Compression Ratio : {compression:.3f}\n")
        f.write(f"Execution Time    : {processing_time_value:.3f} seconds\n")
    return report


def performance_graph(metrics, output_dir):
    mse, snr, psnr, ssim_value = metrics
    plt.figure(figsize=(6, 4))
    values = [0 if v == float("inf") else v for v in (mse, snr, psnr, ssim_value)]
    plt.bar(["MSE", "SNR", "PSNR", "SSIM"], values)
    plt.title("Performance Comparison")
    plt.ylabel("Value")
    graph = os.path.join(output_dir, "performance_graph.png")
    plt.savefig(graph, bbox_inches="tight")
    plt.close()
    return graph


def compare_images(original, watermarked):
    mse, snr, psnr, ssim_value = calculate_metrics(original, watermarked)
    entropy_original = calculate_entropy(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY))
    entropy_watermarked = calculate_entropy(cv2.cvtColor(watermarked, cv2.COLOR_BGR2GRAY))
    return pd.DataFrame(
        {
            "Metric": ["MSE", "SNR", "PSNR", "SSIM", "Entropy (Original)", "Entropy (Watermarked)"],
            "Value": [mse, snr, psnr, ssim_value, entropy_original, entropy_watermarked],
        }
    )


def plot_metric_graph(df, output_dir):
    plt.figure(figsize=(8, 5))
    plt.bar(df["Metric"], df["Value"])
    plt.xticks(rotation=20)
    plt.ylabel("Metric Value")
    plt.title("Image Quality Comparison")
    plt.tight_layout()
    graph_path = os.path.join(output_dir, "Quality_Comparison.png")
    plt.savefig(graph_path)
    plt.close()
    return graph_path


# ---------------------------------------------------------------------------
# Graphs / dashboard
# ---------------------------------------------------------------------------

def generate_graphs(gray_img, color_img, watermarked_img, output_dir, metrics):
    graph_paths = []
    mse, snr, psnr, ssim_value = metrics

    plt.figure(figsize=(6, 4))
    plt.hist(gray_img.ravel(), 256, [0, 256], color="black")
    plt.title("Original Image Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    path = os.path.join(output_dir, "graph1_histogram.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    graph_paths.append(path)

    plt.figure(figsize=(6, 4))
    for i, c in enumerate(("b", "g", "r")):
        hist = cv2.calcHist([color_img], [i], None, [256], [0, 256])
        plt.plot(hist, color=c)
    plt.title("RGB Histogram")
    plt.xlabel("Pixel Value")
    plt.ylabel("Pixels")
    path = os.path.join(output_dir, "graph2_rgb.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    graph_paths.append(path)

    difference = cv2.absdiff(color_img, watermarked_img)
    plt.figure(figsize=(6, 4))
    plt.hist(difference.ravel(), bins=256, color="purple")
    plt.title("Difference Histogram")
    path = os.path.join(output_dir, "graph3_difference.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    graph_paths.append(path)

    segmented = threshold_segmentation(gray_img)
    plt.figure(figsize=(6, 4))
    plt.imshow(segmented, cmap="gray")
    plt.axis("off")
    plt.title("Otsu Segmentation")
    path = os.path.join(output_dir, "graph10_segmentation.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    graph_paths.append(path)

    return graph_paths


def create_dashboard(original, enhanced, segmented, edges, watermarked, output_dir):
    plt.figure(figsize=(14, 8))
    plt.subplot(2, 3, 1)
    plt.imshow(original, cmap="gray")
    plt.title("Original")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(enhanced, cmap="gray")
    plt.title("Enhanced (CLAHE)")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.imshow(segmented, cmap="gray")
    plt.title("Segmentation")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(edges, cmap="gray")
    plt.title("Canny Edge")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(watermarked, cv2.COLOR_BGR2RGB))
    plt.title("Final Watermarked")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.hist(original.ravel(), 256, [0, 256], color="black")
    plt.title("Histogram")

    dashboard_path = os.path.join(output_dir, "Comparison_Dashboard.png")
    plt.tight_layout()
    plt.savefig(dashboard_path, dpi=300)
    plt.close()
    return dashboard_path


# ---------------------------------------------------------------------------
# Robustness tests
# ---------------------------------------------------------------------------

def jpeg_attack(image, output_dir, quality=50):
    path = os.path.join(output_dir, "attack_jpeg.jpg")
    cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imread(path)


def gaussian_noise_attack(image):
    noise = np.random.normal(0, 10, image.shape)
    attacked = image.astype(np.float32) + noise
    return np.clip(attacked, 0, 255).astype(np.uint8)


def blur_attack(image):
    return cv2.GaussianBlur(image, (7, 7), 0)


def rotate_attack(image):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), 10, 1)
    return cv2.warpAffine(image, matrix, (w, h))


def brightness_attack(image):
    return cv2.convertScaleAbs(image, alpha=1, beta=40)


def salt_pepper_attack(image):
    attacked = image.copy()
    probability = 0.01
    random_map = np.random.rand(*image.shape[:2])
    attacked[random_map < probability] = 0
    attacked[random_map > 1 - probability] = 255
    return attacked


def crop_attack(image):
    h, w = image.shape[:2]
    crop = image[h // 8: 7 * h // 8, w // 8: 7 * w // 8]
    return cv2.resize(crop, (w, h))


def robustness_test(watermarked_image, output_dir):
    attacks = {
        "JPEG": jpeg_attack(watermarked_image, output_dir),
        "Gaussian_Noise": gaussian_noise_attack(watermarked_image),
        "Blur": blur_attack(watermarked_image),
        "Rotation": rotate_attack(watermarked_image),
        "Brightness": brightness_attack(watermarked_image),
        "SaltPepper": salt_pepper_attack(watermarked_image),
        "Cropping": crop_attack(watermarked_image),
    }
    results = {}
    for name, img in attacks.items():
        save = os.path.join(output_dir, f"{name}.png")
        cv2.imwrite(save, img)
        verified, _ = verify_watermark(img, PASSWORD)
        results[name] = "PASS" if verified else "FAIL"
    return results


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def create_database(output_dir):
    db_path = os.path.join(output_dir, "Ultrasound_Project.db")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS ProjectRecords(
            ID INTEGER PRIMARY KEY AUTOINCREMENT,
            PatientName TEXT,
            DateTime TEXT,
            ImageHash TEXT,
            MSE REAL,
            SNR REAL,
            PSNR REAL,
            SSIM REAL,
            BER REAL,
            NC REAL,
            WatermarkStatus TEXT,
            ReportPath TEXT
        )
        """
    )
    conn.commit()
    conn.close()
    return db_path


def insert_record(db_path, patient, image_hash, metrics, ber, nc, watermark_status, report_path):
    mse, snr, psnr, ssim_value = metrics
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO ProjectRecords(
            PatientName, DateTime, ImageHash, MSE, SNR, PSNR, SSIM, BER, NC,
            WatermarkStatus, ReportPath
        )
        VALUES(?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            patient,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            image_hash,
            mse,
            snr,
            psnr,
            ssim_value,
            ber,
            nc,
            watermark_status,
            report_path,
        ),
    )
    conn.commit()
    conn.close()


def create_user_database(db_dir):
    db_path = os.path.join(db_dir, "Users.db")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS Users(
            Username TEXT PRIMARY KEY,
            Password TEXT
        )
        """
    )
    cursor.execute(
        "INSERT OR IGNORE INTO Users VALUES(?, ?)",
        (DEFAULT_LOGIN_USER, DEFAULT_LOGIN_PASSWORD),
    )
    conn.commit()
    conn.close()
    return db_path


def verify_login(db_path, username, password):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM Users WHERE Username=? AND Password=?", (username, password))
    result = cursor.fetchone()
    conn.close()
    return result is not None


# ---------------------------------------------------------------------------
# PDF (Pillow-based, no fpdf)
# ---------------------------------------------------------------------------

PAGE_SIZE = (1240, 1754)


def _pdf_fonts():
    try:
        title = ImageFont.truetype("arial.ttf", 36)
        body = ImageFont.truetype("arial.ttf", 22)
    except Exception:
        title = ImageFont.load_default()
        body = title
    return title, body


def _blank_page():
    return Image.new("RGB", PAGE_SIZE, "white")


def _text_page(title, lines):
    page = _blank_page()
    draw = ImageDraw.Draw(page)
    font_title, font_body = _pdf_fonts()
    draw.text((60, 50), title, fill=(0, 0, 0), font=font_title)
    y = 120
    for line in lines:
        draw.text((60, y), str(line), fill=(20, 20, 20), font=font_body)
        y += 34
        if y > PAGE_SIZE[1] - 80:
            break
    return page


def _image_page(image_path, title):
    page = _blank_page()
    draw = ImageDraw.Draw(page)
    font_title, _ = _pdf_fonts()
    draw.text((60, 40), title, fill=(0, 0, 0), font=font_title)
    picture = Image.open(image_path).convert("RGB")
    max_w, max_h = 1120, 1540
    picture.thumbnail((max_w, max_h))
    x = (PAGE_SIZE[0] - picture.width) // 2
    page.paste(picture, (x, 100))
    return page


def _encrypt_pdf(pdf_path, locked_pdf, password):
    reader = PdfReader(pdf_path)
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    encrypted = False
    for attempt in (
        lambda: writer.encrypt(password),
        lambda: writer.encrypt(user_password=password),
        lambda: writer.encrypt(user_password=password, owner_password=password),
        lambda: writer.encrypt(password, password),
    ):
        try:
            attempt()
            encrypted = True
            break
        except TypeError:
            continue
    if not encrypted:
        raise RuntimeError("Could not password-protect the PDF.")
    with open(locked_pdf, "wb") as f:
        writer.write(f)
    return locked_pdf


def create_pdf(image_path, password, output_dir, owner, graph_paths, metrics):
    pdf_path = os.path.join(output_dir, "Ultrasound_Report.pdf")
    locked_pdf = os.path.join(output_dir, "Ultrasound_Report_Locked.pdf")

    pages = [
        _text_page(
            "ULTRASOUND IMAGE SECURITY REPORT",
            [
                f"Owner : {owner}",
                "Department : Electronics and Communication Engineering",
                "Major Project - Secure Ultrasound Image Watermarking",
                "",
                "This report includes processed images, watermarking",
                "results, quality metrics and a password-protected copy.",
            ],
        )
    ]

    all_images = [image_path] + [p for p in graph_paths if p and os.path.exists(p)]
    for path in all_images:
        title = os.path.splitext(os.path.basename(path))[0].replace("_", " ").title()
        pages.append(_image_page(path, title))

    mse, snr, psnr, ssim_value = metrics
    pages.append(
        _text_page(
            "Image Quality Metrics",
            [
                f"MSE   : {_fmt_metric(mse)}",
                f"SNR   : {_fmt_metric(snr)} dB",
                f"PSNR  : {_fmt_metric(psnr)} dB",
                f"SSIM  : {_fmt_metric(ssim_value)}",
            ],
        )
    )
    pages.append(
        _text_page(
            "Conclusion",
            [
                "This project combines Digital Image Processing,",
                "watermarking, hashing and encrypted PDF reports.",
                "It is suitable for secure ultrasound image storage.",
            ],
        )
    )

    pages[0].save(pdf_path, save_all=True, append_images=pages[1:], resolution=150)
    return _encrypt_pdf(pdf_path, locked_pdf, password)


# ---------------------------------------------------------------------------
# Main pipeline (returns a result dict instead of showing a messagebox)
# ---------------------------------------------------------------------------

def run_pipeline(name: str, image_path: str, output_dir: str) -> dict:
    start = time.time()
    password = PASSWORD
    create_output_folder(output_dir)

    gray_img = read_medical_image(image_path)
    if gray_img is None:
        raise ValueError("Invalid image file.")

    cv2.imwrite(os.path.join(output_dir, "original.png"), gray_img)

    enhanced_img = clahe_enhancement(gray_img)
    color_img = cv2.applyColorMap(enhanced_img, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(output_dir, "color_image.png"), color_img)

    invisible_img = add_invisible_watermark(color_img, password)
    cv2.imwrite(os.path.join(output_dir, "invisible_watermark.png"), invisible_img)

    final_img = add_visible_watermark(invisible_img, name)
    final_path = os.path.join(output_dir, "final_watermarked.png")
    cv2.imwrite(final_path, final_img)

    save_processed_images(enhanced_img, output_dir)
    save_watermark_information(name, output_dir)

    _, canny = edge_detection(enhanced_img)
    segmented = threshold_segmentation(enhanced_img)

    metrics = calculate_metrics(color_img, invisible_img)
    stats = image_statistics(enhanced_img)
    noise = estimate_noise(enhanced_img)
    save_analysis_report(metrics, stats, noise, output_dir)

    verified, extracted = verify_watermark(invisible_img, password)
    tamper_status, original_hash, final_hash = detect_tampering(color_img, invisible_img)
    save_authentication_report(output_dir, verified, extracted, tamper_status, original_hash, final_hash)

    image_hash = generate_hash(final_img)
    qr_path = generate_qr(name, image_hash, output_dir)
    save_hash(image_hash, output_dir)
    save_encrypted_watermark(encrypt_watermark(name), output_dir)
    create_qr_code(image_hash, output_dir)

    compressed_path = compress_image(final_path, output_dir)
    ber = calculate_ber(color_img.flatten(), invisible_img.flatten())
    nc = normalized_correlation(color_img, invisible_img)
    execution = processing_time(start)
    ratio = file_compression_ratio(final_path, compressed_path)
    save_performance_report(output_dir, metrics, ber, nc, execution, ratio)

    graph_paths = generate_graphs(enhanced_img, color_img, invisible_img, output_dir, metrics)
    graph_paths.extend(save_dwt_images(enhanced_img, output_dir))
    graph_paths.append(performance_graph(metrics, output_dir))

    dashboard = create_dashboard(gray_img, enhanced_img, segmented, canny, final_img, output_dir)
    graph_paths.append(dashboard)

    robustness_results = robustness_test(invisible_img, output_dir)

    comparison_df = compare_images(color_img, invisible_img)
    comparison_graph = plot_metric_graph(comparison_df, output_dir)
    graph_paths.append(comparison_graph)

    locked_pdf = create_pdf(final_path, password, output_dir, owner=name, graph_paths=graph_paths, metrics=metrics)

    database = create_database(output_dir)
    status = "Verified" if verified else "Failed"
    insert_record(database, name, image_hash, metrics, ber, nc, status, locked_pdf)

    mse, snr, psnr, ssim_value = metrics
    return {
        "owner": name,
        "watermarked_image": final_path,
        "pdf_report": locked_pdf,
        "pdf_password": password,
        "qr_code": qr_path,
        "dashboard": dashboard,
        "image_hash": image_hash,
        "watermark_verified": verified,
        "tamper_status": tamper_status,
        "metrics": {
            "mse": None if mse == float("inf") else mse,
            "snr": None if snr == float("inf") else snr,
            "psnr": None if psnr == float("inf") else psnr,
            "ssim": ssim_value,
            "ber": ber,
            "nc": nc,
        },
        "statistics": stats,
        "robustness": robustness_results,
        "execution_seconds": execution,
    }
