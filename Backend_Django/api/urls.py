# ============================================================
# api/urls.py — Routage des endpoints de l'API
# ============================================================
from django.urls import path
from . import views

urlpatterns = [
    path("health/",        views.health,            name="health"),
    path("model-info/",    views.model_info,        name="model-info"),
    path("predict/",       views.predict,           name="predict"),
    path("predict-batch/", views.predict_batch_view, name="predict-batch"),
]
