# ============================================================
# api/serializers.py — Validation des entrées REST
# ============================================================
from rest_framework import serializers


class PredictRequestSerializer(serializers.Serializer):
    """Corps attendu pour POST /api/predict/."""
    model = serializers.ChoiceField(choices=["cnn", "lstm"], default="cnn")
    features = serializers.DictField(
        child=serializers.FloatField(),
        allow_empty=False,
    )
    