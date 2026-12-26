from flask import Flask, render_template, request, jsonify, send_file
import cv2
import numpy as np
from PIL import Image
import io
import base64
from sklearn.cluster import KMeans
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

# Paleta de referência simplificada de linhas de bordado (DMC-inspired)
THREAD_PALETTE = [
    {"code": "310", "name": "Preto Nanquim", "hex": "#231F20"},
    {"code": "BLANC", "name": "Branco Algodão", "hex": "#F8F6F2"},
    {"code": "3713", "name": "Rosa Pálido", "hex": "#F5D0D1"},
    {"code": "3354", "name": "Rosa Antigo", "hex": "#E2A3A8"},
    {"code": "3721", "name": "Malva Queimado", "hex": "#A85E63"},
    {"code": "3752", "name": "Azul Névoa", "hex": "#C2D3DC"},
    {"code": "931", "name": "Azul Ardósia", "hex": "#6A8294"},
    {"code": "3013", "name": "Verde Sálvia", "hex": "#AEB594"},
    {"code": "3347", "name": "Verde Musgo", "hex": "#718656"},
    {"code": "738", "name": "Linho Claro", "hex": "#E8CEAC"},
    {"code": "436", "name": "Caramelo Suave", "hex": "#C59365"},
    {"code": "840", "name": "Avelã", "hex": "#8D735B"},
    {"code": "317", "name": "Cinza Chumbo", "hex": "#6D6E71"},
    {"code": "762", "name": "Cinza Pérola", "hex": "#DCDCDF"},
]


def hex_to_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)])


def closest_thread(rgb):
    best = None
    best_dist = float("inf")
    for t in THREAD_PALETTE:
        d = np.linalg.norm(rgb - hex_to_rgb(t["hex"]))
        if d < best_dist:
            best_dist = d
            best = t
    return best


def suggest_palette(img_rgb, k=5):
    small = cv2.resize(img_rgb, (96, 96), interpolation=cv2.INTER_AREA)
    pixels = small.reshape(-1, 3)
    try:
        kmeans = KMeans(n_clusters=k, n_init=5, random_state=42)
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_
        counts = np.bincount(labels)
        order = np.argsort(-counts)
    except Exception:
        return THREAD_PALETTE[:k]

    suggested = []
    seen = set()
    for idx in order:
        thread = closest_thread(centers[idx])
        if thread["code"] not in seen:
            seen.add(thread["code"])
            suggested.append(thread)
    return suggested[:k]


def extract_fineline(img_bgr, blur_k=5, low_t=40, high_t=120, invert=False, mode="canny", thickness=1):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    k = blur_k if blur_k % 2 == 1 else blur_k + 1
    k = max(1, min(k, 15))
    blurred = cv2.GaussianBlur(gray, (k, k), 0)

    if mode == "adaptive":
        block = max(11, k * 2 + 1)
        if block % 2 == 0:
            block += 1
        edges = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block, max(2, low_t // 12)
        )
    else:
        edges = cv2.Canny(blurred, low_t, high_t)

    if thickness > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
        edges = cv2.dilate(edges, kernel, iterations=1)

    if not invert:
        result = 255 - edges
    else:
        result = edges
    return edges, result


def contours_to_svg(edges, stroke_hex="#3d2c2e", stroke_width=1.4, min_area=6.0):
    h, w = edges.shape
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    paths = []
    for cnt in contours:
        if cv2.arcLength(cnt, False) < min_area * 2:
            continue
        epsilon = 0.004 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, False)
        if len(approx) < 2:
            continue
        pts = [f"{p[0][0]},{p[0][1]}" for p in approx]
        d = "M " + " L ".join(pts)
        paths.append(
            f'<path d="{d}" fill="none" stroke="{stroke_hex}" '
            f'stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round" />'
        )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}">'
        f'<rect width="100%" height="100%" fill="#FFFFFF" />'
        f'{"".join(paths)}</svg>'
    )
    return svg, len(paths)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/process", methods=["POST"])
def process_image():
    if "image" not in request.files:
        return jsonify({"error": "Nenhuma imagem enviada."}), 400

    file = request.files["image"]
    raw_bytes = file.read()
    if not raw_bytes:
        return jsonify({"error": "O arquivo enviado está vazio."}), 400

    np_arr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return jsonify({"error": "Formato de imagem inválido."}), 400

    # Redimensionar mantendo proporção para performance suave
    max_side = 900
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    try:
        blur_k = int(float(request.form.get("blur", 5)))
        low_t = int(float(request.form.get("low_t", 45)))
        high_t = int(float(request.form.get("high_t", 130)))
        thickness = int(float(request.form.get("thickness", 1)))
    except ValueError:
        return jsonify({"error": "Parâmetros numéricos inválidos."}), 400
    mode = request.form.get("mode", "canny")
    stroke_hex = request.form.get("stroke", "#4a3335")

    edges, preview_gray = extract_fineline(
        img_bgr, blur_k=blur_k, low_t=low_t, high_t=high_t,
        mode=mode, thickness=thickness
    )
    svg_str, path_count = contours_to_svg(edges, stroke_hex=stroke_hex)

    # Preview PNG em base64
    ok, buf = cv2.imencode(".png", preview_gray)
    preview_b64 = base64.b64encode(buf).decode("utf-8") if ok else ""

    # Paleta de linhas sugerida
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    palette = suggest_palette(img_rgb, k=5)

    return jsonify({
        "preview_png": f"data:image/png;base64,{preview_b64}",
        "svg": svg_str,
        "paths": path_count,
        "palette": palette,
        "width": img_bgr.shape[1],
        "height": img_bgr.shape[0]
    })


@app.route("/api/export-pdf", methods=["POST"])
def export_pdf():
    data = request.get_json(force=True)
    preview_b64 = data.get("preview_png", "")
    title = data.get("title", "Risco de Bordado")
    hoop_cm = float(data.get("hoop_cm", 16))
    palette = data.get("palette", [])

    if "," in preview_b64:
        preview_b64 = preview_b64.split(",", 1)[1]
    img_bytes = base64.b64decode(preview_b64)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    pdf_buf = io.BytesIO()
    c = pdf_canvas.Canvas(pdf_buf, pagesize=A4)
    pw, ph = A4

    # Cabeçalho minimalista e romântico
    c.setStrokeColorRGB(0.84, 0.72, 0.73)
    c.setLineWidth(0.8)
    c.line(2 * cm, ph - 2.3 * cm, pw - 2 * cm, ph - 2.3 * cm)

    c.setFillColorRGB(0.32, 0.23, 0.24)
    c.setFont("Times-Roman", 18)
    c.drawString(2 * cm, ph - 1.9 * cm, title)

    c.setFillColorRGB(0.55, 0.45, 0.46)
    c.setFont("Helvetica", 9)
    c.drawRightString(pw - 2 * cm, ph - 1.85 * cm, f"Bastidor sugerido: {hoop_cm:.0f} cm  |  ateliê avoiig")

    # Guia circular de bastidor
    cx, cy = pw / 2, ph / 2 + 1.2 * cm
    radius = (hoop_cm / 2) * cm
    c.setDash(4, 4)
    c.setStrokeColorRGB(0.82, 0.68, 0.69)
    c.setLineWidth(1)
    c.circle(cx, cy, radius, stroke=1, fill=0)
    c.setDash()

    # Imagem do risco centralizada dentro do bastidor
    iw, ih = pil_img.size
    max_box = hoop_cm * cm * 0.88
    scale = min(max_box / iw, max_box / ih)
    dw, dh = iw * scale, ih * scale
    c.drawImage(ImageReader(pil_img), cx - dw / 2, cy - dh / 2, width=dw, height=dh)

    # Paleta de linhas sugerida no rodapé
    if palette:
        c.setFillColorRGB(0.32, 0.23, 0.24)
        c.setFont("Times-Italic", 11)
        c.drawString(2 * cm, 4.0 * cm, "Paleta sugerida de linhas:")

        x_pos = 2 * cm
        step = (pw - 4 * cm) / max(len(palette), 1)
        for item in palette:
            hx = item.get("hex", "#333333").lstrip("#")
            r, g, b = int(hx[0:2], 16) / 255, int(hx[2:4], 16) / 255, int(hx[4:6], 16) / 255
            c.setFillColorRGB(r, g, b)
            c.setStrokeColorRGB(0.75, 0.70, 0.70)
            c.circle(x_pos + 0.4 * cm, 3.1 * cm, 0.35 * cm, stroke=1, fill=1)

            c.setFillColorRGB(0.32, 0.23, 0.24)
            c.setFont("Helvetica-Bold", 8)
            c.drawString(x_pos + 0.95 * cm, 3.18 * cm, f"DMC {item.get('code', '')}")
            c.setFont("Helvetica", 7.5)
            c.setFillColorRGB(0.5, 0.42, 0.43)
            c.drawString(x_pos + 0.95 * cm, 2.82 * cm, item.get("name", ""))
            x_pos += step

    c.setFont("Helvetica", 7.5)
    c.setFillColorRGB(0.62, 0.54, 0.55)
    c.drawCentredString(pw / 2, 1.3 * cm, "Imprima em escala 100% (tamanho real) para transferir ao tecido.")

    c.showPage()
    c.save()
    pdf_buf.seek(0)
    return send_file(pdf_buf, mimetype="application/pdf", as_attachment=True, download_name="risco-bordado.pdf")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
