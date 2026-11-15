"""FastAPI app: /v1/predict, /health, /ready, /metrics."""
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api.logging_config import configure_logging
from api.metrics import Metrics
from api.model import LoadedModel, load_model
from api.schemas import PredictRequest, PredictResponse, Prediction
from api.settings import Settings

log = logging.getLogger("api")


def create_app(settings: Settings | None = None,
               loader: Callable[[], LoadedModel] | None = None) -> FastAPI:
    """`loader` is injectable so tests never touch MLflow."""
    settings = settings or Settings.from_env()
    loader = loader or (lambda: load_model(settings.tracking_uri, settings.model_uri))
    metrics = Metrics()
    stop = threading.Event()

    def load_forever(app: FastAPI) -> None:
        # Retry in the background so a slow/unavailable MLflow never blocks /health
        # (a liveness failure would restart the pod pointlessly); /ready stays false meanwhile.
        while not stop.is_set():
            try:
                app.state.model = loader()
                metrics.set_model_version(app.state.model.version)
                log.info("model loaded", extra={"model_version": app.state.model.version})
                return
            except Exception as exc:  # noqa: BLE001 - any failure means "not ready, retry"
                log.error("model load failed, retrying", extra={"error": f"{type(exc).__name__}: {exc}"})
                stop.wait(settings.load_retry_seconds)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        thread = threading.Thread(target=load_forever, args=(app,), daemon=True, name="model-loader")
        thread.start()
        yield
        stop.set()

    app = FastAPI(title="Ticket triage API", version="1.0.0", lifespan=lifespan)
    app.state.metrics = metrics
    app.state.settings = settings

    @app.middleware("http")
    async def observe(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            elapsed = time.perf_counter() - start
            route = request.scope.get("route")
            path = route.path if route else "unmatched"   # templated path keeps label cardinality bounded
            metrics.requests.labels(request.method, path, str(status)).inc()
            metrics.latency.labels(request.method, path).observe(elapsed)
            if path not in ("/metrics", "/health", "/ready"):
                log.info("request", extra={"method": request.method, "path": path, "status": status,
                                           "duration_ms": round(elapsed * 1000, 1)})

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        # Default FastAPI echoes the offending input back; drop it so message text never leaves in errors.
        errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict:
        model = app.state.model
        if model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return {"status": "ready", "model_version": model.version}

    @app.get("/metrics")
    def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/predict", response_model=PredictResponse)
    def predict(body: PredictRequest) -> PredictResponse:
        model = app.state.model
        if model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        results = model.predictor.predict(body.texts)
        predictions = []
        for text, (intent, confidence) in zip(body.texts, results):
            review = confidence < settings.confidence_threshold
            metrics.predictions.labels(intent, model.version).inc()
            metrics.confidence.labels(model.version).observe(confidence)
            metrics.input_chars.observe(len(text))
            if review:
                metrics.human_review.labels(model.version).inc()
            predictions.append(Prediction(text=text, intent=intent, confidence=round(confidence, 4),
                                          needs_human_review=review))
        log.info("predicted", extra={"batch_size": len(predictions), "model_version": model.version})
        return PredictResponse(model_version=model.version, predictions=predictions)

    return app


def build_app() -> FastAPI:
    """Entry point for uvicorn: `uvicorn api.main:build_app --factory`."""
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    return create_app(settings)
