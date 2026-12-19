"""API and view routes for the Digital Image Processing web application."""

import base64
import io
import json

import numpy as np
from flask import Blueprint, current_app, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError

from dip.processor import (
    apply_algorithm,
    get_available_algorithms,
    get_user_goals,
    resolve_algorithm,
)
from dip.spatial_filters import add_salt_and_pepper_noise

api_bp = Blueprint("api", __name__)


def _allowed_extension(filename):
    """Check whether the uploaded filename has a supported JPG or PNG extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in current_app.config["ALLOWED_EXTENSIONS"]


def _decode_uploaded_image(file_storage):
    """Validate an uploaded image file and return a NumPy array (2D gray or 3D RGB)."""
    if file_storage is None or not file_storage.filename:
        raise ValueError("No image file provided.")

    if not _allowed_extension(file_storage.filename):
        raise ValueError("Unsupported file format. Please upload a JPG or PNG image.")

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            # Verify actual image format matches JPG or PNG before decoding
            img_format = (img.format or "").upper()
            if img_format not in {"JPEG", "PNG"}:
                raise ValueError(
                    "Invalid image content. Only valid JPG and PNG images are supported."
                )

            img = ImageOps.exif_transpose(img)

            # Preserve grayscale images as 2D (L) and convert color images to RGB
            if img.mode in {"L", "LA", "1"}:
                normalized = img.convert("L")
            else:
                normalized = img.convert("RGB")

            return np.array(normalized, dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc
    except OSError as exc:
        raise ValueError("Could not read the uploaded image file.") from exc


def _encode_image_payload(arr):
    """Encode a uint8 NumPy image array as a PNG base64 data URL with metadata."""
    mode = "L" if arr.ndim == 2 else "RGB"
    pil_img = Image.fromarray(arr, mode=mode)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    height, width = arr.shape[:2]
    return {
        "data_url": f"data:image/png;base64,{encoded}",
        "width": int(width),
        "height": int(height),
        "mode": mode,
    }


def _extract_request_params(form):
    """Extract algorithm parameters from JSON 'params' field or direct form fields."""
    params = {}
    raw_json = form.get("params")
    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON in 'params' field.") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Field 'params' must be a JSON object.")
        params.update(parsed)

    reserved_fields = {"algorithm", "goal", "params"}
    for key in form:
        if key not in reserved_fields and form[key] != "" and key not in params:
            params[key] = form[key]

    return params


@api_bp.get("/")
def index():
    """Render the minimal backend test foundation page."""
    return render_template(
        "index.html",
        algorithms=get_available_algorithms(),
        goals=get_user_goals(),
    )


@api_bp.get("/api/health")
def health_check():
    """Return service health status."""
    return jsonify(
        {
            "status": "ok",
            "app": "DIP Studio",
            "phase": 4,
            "algorithms_count": len(get_available_algorithms()),
            "goals_count": len(get_user_goals()),
        }
    )


@api_bp.get("/api/algorithms")
def list_algorithms():
    """Return metadata for all currently implemented algorithms."""
    return jsonify({"success": True, "algorithms": get_available_algorithms()})


@api_bp.get("/api/goals")
def list_goals():
    """Return user-facing goal options mapped to backend algorithms."""
    return jsonify({"success": True, "goals": get_user_goals()})


@api_bp.post("/api/process")
def process_image():
    """Validate uploaded image, run requested algorithm or goal, and return both images."""
    try:
        image_file = request.files.get("image")
        algorithm = request.form.get("algorithm", "").strip() or None
        goal = request.form.get("goal", "").strip() or None

        params = _extract_request_params(request.form)
        resolved_algorithm = resolve_algorithm(
            algorithm_name=algorithm,
            goal_name=goal,
            params=params,
        )

        original_arr = _decode_uploaded_image(image_file)
        processed_arr = apply_algorithm(
            original_arr,
            algorithm_name=resolved_algorithm,
            params=params,
        )

        response = {
            "success": True,
            "algorithm": resolved_algorithm,
            "original": _encode_image_payload(original_arr),
            "result": _encode_image_payload(processed_arr),
        }
        if goal:
            response["goal"] = goal

        return jsonify(response)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@api_bp.post("/api/noise")
def add_noise():
    """Add synthetic salt-and-pepper noise to an image for filter testing."""
    try:
        image_file = request.files.get("image")
        original_arr = _decode_uploaded_image(image_file)
        raw_amount = request.form.get("amount", "0.06").strip()
        try:
            amount = float(raw_amount)
        except ValueError as exc:
            raise ValueError("Parameter 'amount' must be a number.") from exc

        noisy_arr = add_salt_and_pepper_noise(original_arr, amount=amount)
        return jsonify(
            {
                "success": True,
                "algorithm": "salt_and_pepper_noise",
                "original": _encode_image_payload(original_arr),
                "result": _encode_image_payload(noisy_arr),
            }
        )
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
