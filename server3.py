
from flask import Flask, send_file, request, jsonify
from PIL import Image
import numpy as np
import io, os

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@app.route("/read_slice/<filename>", methods=["GET"])
def read_slice(filename):
    slice_idx = int(request.args.get("index", 0))
    plane = request.args.get("plane", "xz")  # xy, xz, yz

    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        return jsonify({"status": "error", "message": "Not Found"}), 404

    try:
        img = Image.open(path)
        pages = []
        i = 0
        while True:
            try:
                img.seek(i)
                pages.append(np.array(img))
                i += 1
            except EOFError:
                break

        volume = np.stack(pages, axis=0)  # shape = (depth, height, width)

        if plane == "xy":
            if slice_idx >= volume.shape[0]:
                return jsonify({"status": "error", "message": "Slice out of range"}), 404
            slice_img = volume[slice_idx, :, :]
        elif plane == "xz":
            if slice_idx >= volume.shape[1]:
                return jsonify({"status": "error", "message": "Slice out of range"}), 404
            slice_img = volume[:, slice_idx, :]
        elif plane == "yz":
            if slice_idx >= volume.shape[2]:
                return jsonify({"status": "error", "message": "Slice out of range"}), 404
            slice_img = volume[:, :, slice_idx]
        else:
            return jsonify({"status": "error", "message": "Invalid plane"}), 400

        if np.max(slice_img) > 0:
            slice_img = (slice_img - np.min(slice_img)) / (np.max(slice_img) - np.min(slice_img)) * 255
        
        slice_img = slice_img.astype(np.uint8)

        png_img = Image.fromarray(slice_img)
        buf = io.BytesIO()
        png_img.save(buf, format="PNG")
        buf.seek(0)
        return send_file(buf, mimetype="image/png",
                         download_name=f"{filename}_slice{slice_idx}_{plane}.png")
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)

