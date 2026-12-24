# SENTINEL IDS — React frontend

React + Vite frontend for the SENTINEL IDS IoT network intrusion detection project.

## Requirements
- Node.js 20 or newer
- npm
- Django backend running at `http://127.0.0.1:8000`

## Run locally
Open a terminal in this folder:

```powershell
npm install
npm run dev
```

Open `http://localhost:5173`.

In a second terminal, run the backend from the project folder:

```powershell
cd Backend_Django
.\.venv\Scripts\Activate.ps1
python manage.py runserver
```

The Vite development server proxies `/api` requests to `http://127.0.0.1:8000`, so the default frontend setup does not require a `.env` file or a separate CORS configuration.

## Build
```powershell
npm run build
npm run preview
```

## Main features
- Dashboard backed by Django dashboard and alerts endpoints.
- CSV traffic analysis using CNN, LSTM, and Decision Tree.
- Model and preprocessing-artifact availability page.
- Security alerts and analysis history from the backend database.
- Settings page with a live API health check.
- Footer navigation, backend status check, and a working Back to top action.

## Upload notes
- The interface accepts CSV files up to 450 MB, matching the backend `MAX_UPLOAD_SIZE` setting supplied for this project.
- Upload the raw 46 CICIoT2023 feature columns. Do not scale the CSV in the browser.
- The optional `label` column is removed by the backend before inference.
- The interface reports the attack classification rate, not model accuracy.
- This is a CSV inference workflow; it does not capture live network packets.

## Configuration
The default API base URL is `/api` and Vite proxies it to Django. Only create a local `.env` file if you need a different API address. Never put secrets in `VITE_*` variables because frontend variables are exposed to the browser.

## Navbar interactions

- Use the **Search** control or press `Ctrl+K` / `Cmd+K` to open the platform page search.
- Type a page or feature name, then press `Enter` to open the first matching page or select a result.
- Press `Escape` or click outside the search panel to close it.
- Select the **R / Researcher** control to open the local workspace menu. It provides the current local role, a shortcut to System Settings, and a backend connection recheck.

The researcher identity is a local display profile only. This frontend does not implement authentication, account editing, or sign-out because no authentication service is configured in the Django backend.
