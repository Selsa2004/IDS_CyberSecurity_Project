from django.conf import settings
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
    return Response({"status":"ok", "service":"IDS CyberSecurity API", "timestamp":timezone.now(), "artifacts":artifacts_status()})

@api_view(["GET"])
def dashboard(request):
    records = AnalysisRecord.objects.all()
    total = sum(r.total_flows for r in records)
    attacks = sum(r.attack_flows for r in records)
    benign = sum(r.benign_flows for r in records)
    alerts = Alert.objects.filter(is_resolved=False).count()
    return Response({"total_flows":total, "attacks_detected":attacks, "benign_traffic":benign,
                     "detection_rate":round(attacks/total*100,2) if total else 0,
                     "active_alerts":alerts, "data_source":"database", "is_demo": total == 0})

@api_view(["GET"])
def models_list(request):
    artifacts = artifacts_status()
    items = [{"id":"cnn","name":"CNN","type":"Deep Learning","available":artifacts["model_cnn"]},
             {"id":"lstm","name":"LSTM","type":"Deep Learning","available":artifacts["model_lstm"]},
             {"id":"decision_tree","name":"Decision Tree","type":"Machine Learning","available":artifacts["model_decision_tree"]}]
    return Response({"models":items,"artifacts_ready":all(artifacts.values()),"artifacts":artifacts})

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
        return Response({"error":"Please attach a CSV file using the 'file' field."}, status=status.HTTP_400_BAD_REQUEST)
    if not uploaded.name.lower().endswith(".csv"):
        return Response({"error":"Only CSV files are accepted."}, status=status.HTTP_400_BAD_REQUEST)
    if uploaded.size > settings.MAX_UPLOAD_SIZE:
        return Response({"error":"File exceeds the 50 MB upload limit."}, status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE)
    if model_key not in {"cnn","lstm","decision_tree"}:
        return Response({"error":"Unknown model. Choose cnn, lstm or decision_tree."}, status=status.HTTP_400_BAD_REQUEST)
    try:
        result = predict_csv(uploaded, model_key)
        record = AnalysisRecord.objects.create(model_name=model_key, filename=uploaded.name,
            total_flows=result["total_flows"], benign_flows=result["benign_flows"],
            attack_flows=result["attack_flows"], detection_rate=result["detection_rate"])
        result["analysis_id"] = record.id
        result["model"] = model_key
        return Response(result)
    except (ValueError, RuntimeError) as exc:
        return Response({"error":str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)
