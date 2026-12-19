FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000 REVAWARE_DB=/data/sessions.sqlite3
WORKDIR /srv/app
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt
COPY revaware ./revaware
COPY app ./app
COPY data ./data
COPY CLAIMS.md ./CLAIMS.md
COPY gunicorn.conf.py .
RUN useradd --system --uid 10001 appuser && mkdir -p /data && chown appuser /data
USER appuser
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT','8000'), timeout=4)"
CMD ["gunicorn", "-c", "gunicorn.conf.py"]
