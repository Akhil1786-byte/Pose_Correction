from flask import Flask, render_template, request, jsonify, send_from_directory
from datetime import datetime
import os

from video_process import process_video

app = Flask(__name__)

UPLOAD_FOLDER = "input_videos"
OUTPUT_FOLDER = "output_videos"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():

    if "video" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["video"]

    if file.filename == "":
        return jsonify({"error": "No file selected"})

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    input_path = os.path.join(
        UPLOAD_FOLDER,
        f"input_{timestamp}.mp4"
    )

    output_path = os.path.join(
        OUTPUT_FOLDER,
        f"output_{timestamp}.mp4"
    )

    file.save(input_path)

    result = process_video(
        input_path,
        output_path
    )
       
    if os.path.exists(input_path):
        os.remove(input_path)
        
    return jsonify({
        "exercise": result["exercise"],
        "video": os.path.basename(
        result["output_video"]
        )
    })


@app.route("/video/<filename>")
def video(filename):

    

    return send_from_directory(
        OUTPUT_FOLDER,
        filename,
        mimetype="video/mp4"
    )
    


if __name__ == "__main__":
    app.run(debug=True)
