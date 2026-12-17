# Sentinel IDS — React Frontend

Dark cybersecurity dashboard for an IoT intrusion detection academic project.

## Requirements
- Node.js 20.19+ or 22.12+
- npm

## Install and run
```bash
npm install
cp .env.example .env
npm run dev
```
Open http://localhost:5173

## Build for production
```bash
npm run build
npm run preview
```

## Backend integration
Set `VITE_API_URL` in `.env` (default: `http://127.0.0.1:8000/api`). The API service in `src/services/api.js` expects:
- `GET /health/`
- `GET /dashboard/`
- `GET /models/`
- `GET /alerts/`
- `GET /history/`
- `POST /predict/` with multipart fields `file` and `model`

The dashboard and alert examples currently use clearly labeled illustrative data. They are not real predictions. Connect Django endpoints before presenting measured metrics.
