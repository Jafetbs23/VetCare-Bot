### CREAR AMBIENTE CIRTUAL

python -m venv .venv
# En Windows: .venv\Scripts\activate
# En Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env


### EJECUTAR EL SERVIDOR 

uvicorn backend.main:app --reload --port 8000

Interfaz Web: [http://127.0.0.1:8000](http://127.0.0.1:8000)
Documentación Swagger OpenAPI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
Métricas de auditoría SQLite: [http://127.0.0.1:8000/api/metrics](http://127.0.0.1:8000/api/metrics)


### Ejecutar la batería de pruebas:

pytest -v