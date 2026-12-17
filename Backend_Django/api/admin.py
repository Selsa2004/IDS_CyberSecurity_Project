from django.contrib import admin
from .models import AnalysisRecord, Alert
admin.site.register(AnalysisRecord)
admin.site.register(Alert)
