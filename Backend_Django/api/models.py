from django.db import models
class AnalysisRecord(models.Model):
    MODEL_CHOICES = [("cnn","CNN"),("lstm","LSTM"),("decision_tree","Decision Tree")]
    model_name = models.CharField(max_length=30, choices=MODEL_CHOICES)
    filename = models.CharField(max_length=255)
    total_flows = models.PositiveIntegerField(default=0)
    benign_flows = models.PositiveIntegerField(default=0)
    attack_flows = models.PositiveIntegerField(default=0)
    detection_rate = models.FloatField(default=0)
    status = models.CharField(max_length=20, default="completed")
    created_at = models.DateTimeField(auto_now_add=True)
    class Meta:
        ordering = ["-created_at"]
class Alert(models.Model):
    SEVERITIES = [("critical","Critical"),("high","High"),("medium","Medium"),("low","Low")]
    attack_type = models.CharField(max_length=120)
    severity = models.CharField(max_length=20, choices=SEVERITIES, default="medium")
    source = models.CharField(max_length=120, blank=True)
    description = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    is_resolved = models.BooleanField(default=False)
    class Meta:
        ordering = ["-created_at"]
