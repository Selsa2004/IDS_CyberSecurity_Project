from django.conf import settings
from django.db import transaction
from django.utils import timezone
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.response import Response
from rest_framework import status

from .models import AnalysisRecord, Alert
from .serializers import AnalysisRecordSerializer, AlertSerializer
from .ml_model import artifacts_status, predict_csv


@api_view(["GET"])
def health(request):
    artifacts = artifacts_status()
    return Response({
        "status": "ok",
        "service": "IDS CyberSecurity API",
        "timestamp": timezone.now(),
        "artifacts": artifacts,
        "artifacts_ready": all(artifacts.values()),
    })


@api_view(["GET"])
def dashboard(request):
    records = AnalysisRecord.objects.all()
    total = sum(r.total_flows for r in records)
    attacks = sum(r.attack_flows for r in records)
    benign = sum(r.benign_flows for r in records)
    alerts = Alert.objects.filter(is_resolved=False).count()
    return Response({
        "total_flows": total,
        "attacks_detected": attacks,
        "benign_traffic": benign,
        "detection_rate": round(attacks / total * 100, 2) if total else 0,
        "active_alerts": alerts,
        "data_source": "database",
        "is_demo": total == 0,
    })


@api_view(["GET"])
def models_list(request):
    artifacts = artifacts_status()
    items = [
        {"id": "cnn", "name": "CNN", "type": "Deep Learning", "available": artifacts["model_cnn"]},
        {"id": "lstm", "name": "LSTM", "type": "Deep Learning", "available": artifacts["model_lstm"]},
        {"id": "decision_tree", "name": "Decision Tree", "type": "Machine Learning", "available": artifacts["model_decision_tree"]},
    ]
    preprocessors_ready = all(artifacts[name] for name in ("scaler.pkl", "encoder.pkl", "feature_columns.pkl"))
    return Response({
        "models": items,
        "artifacts_ready": all(artifacts.values()),
        "preprocessors_ready": preprocessors_ready,
        "artifacts": artifacts,
    })


@api_view(["GET"])
def alerts_list(request):
    qs = Alert.objects.all()[:100]
    return Response(AlertSerializer(qs, many=True).data)


@api_view(["GET"])
def history_list(request):
    qs = AnalysisRecord.objects.all()[:100]
    return Response(AnalysisRecordSerializer(qs, many=True).data)


@api_view(["POST"])
@parser_classes([MultiPartParser, FormParser])
def predict(request):
    uploaded = request.FILES.get("file")
    model_key = request.data.get("model", "cnn")

    if not uploaded:
        return Response({"error": "Attach a CSV file using the 'file' field."}, status=status.HTTP_400_BAD_REQUEST)
    if not uploaded.name.lower().endswith(".csv"):
        return Response({"error": "Only CSV files are accepted."}, status=status.HTTP_400_BAD_REQUEST)
    if uploaded.size > settings.MAX_UPLOAD_SIZE:
        max_size_mb = settings.MAX_UPLOAD_SIZE // (1024 * 1024)

        return Response({"error": (f"File exceeds the {max_size_mb} MB upload limit.")},status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE)
    if model_key not in {"cnn", "lstm", "decision_tree"}:
        return Response({"error": "Choose cnn, lstm or decision_tree."}, status=status.HTTP_400_BAD_REQUEST)

    try:
        result = predict_csv(uploaded, model_key)
        with transaction.atomic():
            record = AnalysisRecord.objects.create(
                model_name=model_key,
                filename=uploaded.name,
                total_flows=result["total_flows"],
                benign_flows=result["benign_flows"],
                attack_flows=result["attack_flows"],
                detection_rate=result["detection_rate"],
            )
            # Create one grouped alert per detected attack class, not one alert per row.
            for attack_type, count in result["class_distribution"].items():
                normalized = "".join(ch for ch in attack_type.lower() if ch.isalpha())
                if normalized not in {"benign", "benigntraffic", "normal", "normaltraffic"}:
                    severity = "high" if count >= 100 else "medium" if count >= 10 else "low"
                    Alert.objects.create(
                        attack_type=attack_type,
                        severity=severity,
                        source=uploaded.name[:120],
                        description=f"{count} flows classified as {attack_type} by {model_key.upper()} in analysis #{record.id}.",
                    )
        result["analysis_id"] = record.id
        result["model"] = model_key
        return Response(result, status=status.HTTP_200_OK)
    except ValueError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
    except RuntimeError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)

