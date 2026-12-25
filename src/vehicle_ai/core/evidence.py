"""Evidence scoring shared by tracking and recording. Pure: no file access."""

IMAGE_FIELDS = {"detected": "Danh sách ảnh xe", "plate": "Danh sách ảnh biển"}


def evidence_quality(sample) -> float:
    """Visual quality used for evidence gates.

    Plate samples rank by visual quality x OCR score; gates already test the
    OCR score separately, so they compare the visual part alone.
    """
    return sample.get("visual_quality_score", sample.get("quality_score", 0))
