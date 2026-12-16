from django.shortcuts import render

# Create your views here.
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
import pandas as pd

from .ml_model import get_all, predict_single, predict_batch
from .serializers import PredictRequestSerializer


@api_view(["GET"])
def health(request):
    return Response({"status": "ok"})


@api_view(["GET"])
def model_info(request):
    data = get_all()
    return Response({
        "metrics": {
            "cnn":  data["metrics_cnn"],
            "lstm": data["metrics_lstm"],
            "dt":   data["metrics_dt"],
        },
        "comparison": data["comparison"],
        "num_classes": len(data["encoder"].classes_),
        "classes": [str(c) for c in data["encoder"].classes_],
        "benign_class": str(data["encoder"].classes_[data["benign_idx"]]),
    })


@api_view(["POST"])
def predict(request):
    serializer = PredictRequestSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
    try:
        result = predict_single(
            serializer.validated_data["features"],
            model_name=serializer.validated_data["model"],
        )
        return Response(result)
    except ValueError as e:
        return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
    except Exception as e:
        return Response({"error": f"Erreur interne: {e}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(["POST"])
def predict_batch_view(request):
    try:
        if "file" not in request.FILES:
            return Response(
                {"error": "Fichier CSV manquant (clé 'file')"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        model_name = request.data.get("model", "cnn")
        df = pd.read_csv(request.FILES["file"])
        result = predict_batch(df, model_name=model_name)
        n = len(result["predictions_id"])
        n_attack = int(sum(result["is_attack"]))
        return Response({
            "model": model_name,
            "total": n,
            "attack_count": n_attack,
            "benign_count": n - n_attack,
            "results": result,
        })
    except ValueError as e:
        return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
    except Exception as e:
        return Response({"error": f"Erreur interne: {e}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
    