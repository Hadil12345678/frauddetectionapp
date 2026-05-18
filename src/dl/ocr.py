import pytesseract
import cv2

# مهم في Windows (بدل path حسب وين نصّبت Tesseract)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def extract_text(image_path):
    # قراءة الصورة
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"❌ Image not found: {image_path}")

    # تحويل grayscale (يحسن OCR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # threshold (يحسن النص)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

    # استخراج النص
    text = pytesseract.image_to_string(thresh)

    return text.strip()