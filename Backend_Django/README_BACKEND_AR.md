# Django Backend — IDS CyberSecurity

## 1) المتطلبات
- Python 3.10 أو أحدث (يفضّل Python 3.11/3.12)
- Node.js للواجهة الأمامية

## 2) تثبيت وتشغيل Backend
افتح Terminal داخل `2_Backend_Django` ثم نفّذ:

Windows:
```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

Linux/macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

افتح `http://127.0.0.1:8000/api/health/` للتأكد من أن الخادم يعمل.

## 3) ربط React
في مجلد `3_Frontend_React` أنشئ ملف `.env` يحتوي على:
```env
VITE_API_URL=http://127.0.0.1:8000/api
```
ثم شغّل `npm install` و`npm run dev` في نافذة Terminal ثانية.

## 4) أين أضع نماذج Machine Learning؟
انسخ ملفاتك إلى `1_Data_and_AI/saved_models/`:
- `best_cnn_model.keras`
- `best_lstm_model.keras`
- `dt_model.pkl` (يجب أن تصدّري Decision Tree بهذا الاسم من التدريب)
- `scaler.pkl`
- `encoder.pkl`
- `feature_columns.pkl`

**مهم:** لا يكفي وجود ملفات النماذج فقط؛ يجب أن تكون قد دُرّبت بنفس ترتيب الـfeatures ونفس scaler/encoder المستخدمين هنا. كما أن ملفات الـCSV المرفوعة يجب أن تحتوي على أعمدة الـfeatures نفسها. لا ترفعي عمود label مطلوباً للتنبؤ؛ إن وُجد فسيتم تجاهله.

لتشغيل CNN/LSTM بعد تجهيز artifacts، ثبّتي TensorFlow في نفس البيئة الافتراضية:
```bash
pip install tensorflow
```
قد تكون حزمة TensorFlow كبيرة، لذا لا تثبتيها إلا إذا أردت تشغيل CNN/LSTM الآن. Decision Tree لا يحتاج TensorFlow.

## 5) API endpoints
- `GET /api/health/`
- `GET /api/dashboard/`
- `GET /api/models/`
- `GET /api/alerts/`
- `GET /api/history/`
- `POST /api/predict/` — multipart form: `file` + `model` (`cnn`, `lstm`, `decision_tree`)

## 6) الحالة الحالية وحدودها
- هذا Backend تأسيسي قابل للتشغيل، مع SQLite وCORS وواجهات API.
- Dashboard وAlerts وHistory تقرأ من قاعدة البيانات؛ ستظل الإحصائيات صفراً حتى تُجرى تحليلات حقيقية أو تُضاف سجلات.
- Endpoint التنبؤ يتحقق من الملف والـartifacts، ويرجع رسالة واضحة إذا كانت النماذج أو أدوات المعالجة غير موجودة.
- لا يوجد التقاط مباشر لحزم الشبكة (Live Packet Capture). التحليل الحالي مصمم لملفات CSV.
- `SECRET_KEY` و`DEBUG=True` إعدادات تطوير محلي فقط وليست للنشر العام.
