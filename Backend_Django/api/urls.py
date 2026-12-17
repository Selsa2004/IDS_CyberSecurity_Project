from django.urls import path
from . import views
urlpatterns = [
    path("health/", views.health), path("dashboard/", views.dashboard),
    path("models/", views.models_list), path("alerts/", views.alerts_list),
    path("history/", views.history_list), path("predict/", views.predict),
]
