import os
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query

from recsys.serving.bundle import Bundle, BundleError, load_bundle
from recsys.serving.service import MetroRequired, UnknownMetro, recommend


def create_app(bundle: Bundle) -> FastAPI:
    app = FastAPI()

    @app.get("/recommend")
    def recommendations(
        user_id: Annotated[str, Query(min_length=1)],
        k: Annotated[int, Query(ge=1, le=100)] = 10,
        metro: str | None = None,
    ):
        try:
            result = recommend(bundle, user_id, k, metro)
        except (UnknownMetro, MetroRequired) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return {
            **asdict(result),
            "bundle": {key: bundle.manifest[key] for key in ("cutoff", "git_commit")},
        }

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    @app.get("/metadata")
    def metadata():
        return bundle.manifest

    return app


def app_from_env() -> FastAPI:
    if "RECSYS_BUNDLE" not in os.environ:
        raise BundleError("RECSYS_BUNDLE is required; run `make bundle` first")
    return create_app(load_bundle(Path(os.environ["RECSYS_BUNDLE"])))
