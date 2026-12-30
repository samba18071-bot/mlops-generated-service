"""Prediction utilities for the low‑light enhancement service.

The module defines Pydantic request/response models and a thin wrapper around
the ``UnifiedPipeline`` class used in the original notebook.  All heavy imports
(e.g., ``cv2`` and the custom ``enhancement`` package) are performed lazily
inside functions so that importing the module has no side effects.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field, conlist

# ---------------------------------------------------------------------------
# Pydantic schemas (Pydantic v2 syntax)
# ---------------------------------------------------------------------------

class Detection(BaseModel):
    class_name: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    box: conlist(int, min_length=4, max_length=4) = Field(...)

class PredictRequest(BaseModel):
    image_path: str = Field(..., min_length=1, description="Path to the input image")

class PredictResponse(BaseModel):
    enhanced_image_path: str = Field(..., description="Path where the enhanced image was saved")
    detections: List[Detection] = Field(default_factory=list)

# ---------------------------------------------------------------------------
# Lazy loader for the heavy pipeline implementation
# ---------------------------------------------------------------------------

def _load_pipeline() -> "UnifiedPipeline":
    """Import and instantiate ``UnifiedPipeline`` on demand.

    The function imports the required classes only when it is called, keeping
    the module import side‑effect free.  ``UnifiedPipeline`` is expected to be
    available in the project's ``pipeline`` package.
    """
    from pipeline.unified_pipeline import UnifiedPipeline

    # The configuration mirrors the one used in the notebook for the adaptive
    # enhancer.  Adjust as needed for production.
    return UnifiedPipeline(
        enhancer_type="adaptive",
        denoise_method="bilateral",
        engine="opencv_dnn",
        conf_threshold=0.25,
    )

# Cache the pipeline after the first successful load – this mimics the
# behaviour of a model loaded during FastAPI's lifespan event.
_pipeline_instance: "UnifiedPipeline | None" = None

def get_pipeline() -> "UnifiedPipeline":
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = _load_pipeline()
    return _pipeline_instance

# ---------------------------------------------------------------------------
# Core prediction function
# ---------------------------------------------------------------------------

def predict(request: PredictRequest) -> PredictResponse:
    """Run the enhancement pipeline on ``request.image_path``.

    The function:

    1. Loads the image with OpenCV (imported lazily).
    2. Executes ``UnifiedPipeline.process`` with detection enabled.
    3. Persists the enhanced image to a temporary location under ``outputs/``.
    4. Returns a ``PredictResponse`` containing the path and any detections.
    """
    # Lazy import of heavy dependencies
    import cv2

    img_path = Path(request.image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Input image not found: {img_path}")

    # Load the raw image (BGR as used by OpenCV)
    raw_img = cv2.imread(str(img_path))
    if raw_img is None:
        raise ValueError(f"Failed to read image with OpenCV: {img_path}")

    pipeline = get_pipeline()

    # ``process`` returns a dictionary – we rely on the keys used in the
    # notebook (e.g., ``enhanced`` for the enhanced image and ``detections``
    # for detection results).  The exact structure may differ in a real
    # implementation; this wrapper is defensive.
    result = pipeline.process(
        input_path=str(img_path),
        output_path=None,  # we will handle saving ourselves
        run_detection=True,
        save_comparison=False,
    )

    # ---------------------------------------------------------------------
    # Persist the enhanced image
    # ---------------------------------------------------------------------
    enhanced_img = result.get("enhanced")
    if enhanced_img is None:
        # Fallback – some pipelines may return the image under a different key.
        enhanced_img = result.get("output_image")
    if enhanced_img is None:
        raise RuntimeError("Pipeline did not return an enhanced image.")

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    enhanced_path = outputs_dir / f"enhanced_{uuid.uuid4().hex[:8]}.png"
    cv2.imwrite(str(enhanced_path), enhanced_img)

    # ---------------------------------------------------------------------
    # Gather detections (if any)
    # ---------------------------------------------------------------------
    detections_raw = result.get("detections", [])
    detections: List[Detection] = []
    for det in detections_raw:
        # The notebook's detector returns a dict with ``class_name``,
        # ``confidence`` and ``box_xyxy``.  We map those to the Pydantic model.
        if not isinstance(det, dict):
            continue
        detections.append(
            Detection(
                class_name=det.get("class_name", "unknown"),
                confidence=float(det.get("confidence", 0.0)),
                box=det.get("box_xyxy", [0, 0, 0, 0]),
            )
        )

    return PredictResponse(
        enhanced_image_path=str(enhanced_path),
        detections=detections,
    )
