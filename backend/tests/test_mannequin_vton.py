"""Automated mocked tests for Stylista Mannequin VTON API, orchestration, persistence,
restart recovery, privacy, gender handling, and the independent vton_worker service.

Requires ZERO GPU, ZERO model weights, and ZERO external network calls.
Run from backend/:
    python -m unittest tests/test_mannequin_vton.py -v
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BACKEND = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "ml"))
os.environ.setdefault("SECRET_KEY", "test-secret-key-mannequin-vton")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402
from sqlalchemy import create_engine, event  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import database  # noqa: E402
import main as app_main  # noqa: E402
import models.clothing  # noqa: E402,F401
import models.feedback  # noqa: E402,F401
import models.outfit  # noqa: E402,F401
import models.user  # noqa: E402,F401
import routers.auth as auth_router  # noqa: E402
import routers.clothing as clothing_router  # noqa: E402
import routers.composed_looks as composed_looks_router  # noqa: E402
import security  # noqa: E402
from models.clothing import ClothingCategory, ClothingItem  # noqa: E402
from services import mannequin_vton as vton_service  # noqa: E402


def _make_png(color: tuple[int, int, int], size: tuple[int, int] = (48, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class MannequinVtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmp.name)

        cls.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )

        @event.listens_for(cls.engine, "connect")
        def _sqlite_setup(dbapi_connection, _record):
            dbapi_connection.execute("ATTACH DATABASE ':memory:' AS dbo")
            dbapi_connection.create_function("getdate", 0, lambda: "2026-12-06 01:00:00")

        database.Base.metadata.create_all(cls.engine)
        cls.Session = sessionmaker(bind=cls.engine, autoflush=False, autocommit=False)

        with cls.Session() as db:
            for name in [
                "Tops", "Bottoms", "Dresses", "Outerwear", "Shoes", "Bags",
                "Accessories", "Kurti", "Kurta (Men)", "Dupatta", "Hijab",
            ]:
                db.add(ClothingCategory(CategoryName=name))
            db.commit()

        def _override_db():
            db = cls.Session()
            try:
                yield db
            finally:
                db.close()

        cls.uploads_dir = cls.tmp_path / "uploads"
        cls.uploads_dir.mkdir(parents=True, exist_ok=True)
        cls.vton_root = cls.uploads_dir / "mannequin_vton"
        cls.vton_images = cls.vton_root / "images"
        cls.vton_jobs = cls.vton_root / "jobs"

        cls.female_mannequin_path = cls.tmp_path / "female_mannequin.png"
        cls.female_mannequin_path.write_bytes(_make_png((235, 232, 226), (96, 128)))

        cls.patches = [
            patch.object(vton_service, "UPLOAD_DIRECTORY", cls.uploads_dir),
            patch.object(vton_service, "VTON_ROOT_DIR", cls.vton_root),
            patch.object(vton_service, "VTON_IMAGES_DIR", cls.vton_images),
            patch.object(vton_service, "VTON_JOBS_DIR", cls.vton_jobs),
            patch.object(
                vton_service,
                "MANNEQUIN_FILES",
                {"female": cls.female_mannequin_path, "male": None},
            ),
            patch.object(clothing_router, "UPLOAD_DIRECTORY", cls.uploads_dir),
            patch.object(composed_looks_router, "UPLOAD_DIRECTORY", cls.uploads_dir),
            patch.object(composed_looks_router, "LOOK_DIRECTORY", cls.uploads_dir / "styled_looks"),
            patch.object(composed_looks_router, "CUTOUT_DIRECTORY", cls.uploads_dir / "cutouts"),
        ]
        for p in cls.patches:
            p.start()

        app_main.app.dependency_overrides[security.get_db] = _override_db
        app_main.app.dependency_overrides[auth_router.get_db] = _override_db
        cls.client = TestClient(app_main.app)

        cls.token_a, cls.user_a_id = cls._register_and_login("alice@stylista.app", "Alice")
        cls.token_b, cls.user_b_id = cls._register_and_login("bob@stylista.app", "Bob")

        # Seed realistic wardrobe items for Alice
        cls.shirt_id = cls._add_item(cls.user_a_id, "Tops", "Pink shirt", "WOMEN-Blouses_Shirts", (245, 200, 210))
        cls.jeans_id = cls._add_item(cls.user_a_id, "Bottoms", "Blue wide-leg jeans", "WOMEN-Denim", (70, 105, 165))
        cls.jacket_id = cls._add_item(cls.user_a_id, "Outerwear", "Sky blue denim jacket", "WOMEN-Jackets_Coats", (130, 175, 215))
        cls.scarf_id = cls._add_item(cls.user_a_id, "Outerwear", "Black jacket", "dupattas", (110, 15, 25))  # real DB edge case!
        cls.shoes_id = cls._add_item(cls.user_a_id, "Shoes", "Burgundy sneakers", None, (100, 25, 35))
        cls.bag_id = cls._add_item(cls.user_a_id, "Bags", "Cream handbag", None, (235, 228, 215))

        # Neutral / ambiguous & male items for gender testing
        cls.neutral_top_id = cls._add_item(cls.user_a_id, "Tops", "Plain shirt", None, (240, 240, 240))
        cls.neutral_pants_id = cls._add_item(cls.user_a_id, "Bottoms", "Dark trousers", None, (40, 40, 45))
        cls.male_kurta_id = cls._add_item(cls.user_a_id, "Kurta (Men)", "Navy kurta", "MEN-Shirts_Polos", (30, 45, 95))

    @classmethod
    def tearDownClass(cls) -> None:
        app_main.app.dependency_overrides.pop(security.get_db, None)
        app_main.app.dependency_overrides.pop(auth_router.get_db, None)
        for p in cls.patches:
            p.stop()
        cls.engine.dispose()
        cls.tmp.cleanup()

    @classmethod
    def _register_and_login(cls, email: str, full_name: str) -> tuple[str, int]:
        r = cls.client.post("/auth/register", json={
            "FullName": full_name,
            "Email": email,
            "Password": "Password123!",
        })
        assert r.status_code in (200, 201), r.text
        login = cls.client.post("/auth/login", json={
            "Email": email,
            "Password": "Password123!",
        })
        assert login.status_code == 200, login.text
        data = login.json()
        return data["access_token"], data["user"]["UserId"]

    @classmethod
    def _add_item(
        cls,
        user_id: int,
        category_name: str,
        item_name: str,
        model_label: str | None,
        color: tuple[int, int, int],
    ) -> int:
        with cls.Session() as db:
            cat = db.query(ClothingCategory).filter_by(CategoryName=category_name).first()
            assert cat is not None, f"Missing category {category_name}"
            fname = f"item_{user_id}_{item_name.lower().replace(' ', '_')}_{time.time_ns()}.png"
            (cls.uploads_dir / fname).write_bytes(_make_png(color))
            item = ClothingItem(
                UserId=user_id,
                CategoryId=cat.CategoryId,
                ItemName=item_name,
                Color="test",
                Style="casual",
                ImagePath=f"/clothing/images/{fname}",
                ModelLabel=model_label,
            )
            db.add(item)
            db.commit()
            db.refresh(item)
            return item.ItemId

    def _headers(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def _poll_until_done(self, token: str, job_id: str, timeout: float = 5.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self.client.get(f"/outfits/mannequin-tryon/jobs/{job_id}", headers=self._headers(token))
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            if body["status"] not in ("queued", "running"):
                return body
            time.sleep(0.05)
        self.fail(f"Job {job_id} did not finish within {timeout}s")

    def test_01_status_endpoint_reports_female_ready_male_disabled(self) -> None:
        with patch.dict(os.environ, {"VTON_WORKER_URL": ""}):
            r = self.client.get("/outfits/mannequin-tryon/status", headers=self._headers(self.token_a))
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertFalse(data["worker_configured"])
        self.assertFalse(data["worker_reachable"])
        self.assertEqual(data["available_mannequins"], {"female": True, "male": False})

    def test_02_ownership_enforced_on_create(self) -> None:
        r = self.client.post(
            "/outfits/mannequin-tryon",
            json={"item_ids": [self.shirt_id, self.jeans_id]},
            headers=self._headers(self.token_b),
        )
        self.assertEqual(r.status_code, 404)

    def test_03_accessories_only_rejected_with_422(self) -> None:
        r = self.client.post(
            "/outfits/mannequin-tryon",
            json={"item_ids": [self.shoes_id, self.bag_id, self.scarf_id]},
            headers=self._headers(self.token_a),
        )
        self.assertEqual(r.status_code, 422)
        self.assertIn("core apparel", r.json()["detail"].lower())

    def test_04_gender_ambiguous_and_conflicting_prompt_user(self) -> None:
        # Neutral outfit (no gender signals) -> needs_gender_selection
        r1 = self.client.post(
            "/outfits/mannequin-tryon",
            json={"item_ids": [self.neutral_top_id, self.neutral_pants_id]},
            headers=self._headers(self.token_a),
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["status"], "needs_gender_selection")
        self.assertIsNone(r1.json()["job_id"])

        # Conflicting male + female outfit -> needs_gender_selection
        r2 = self.client.post(
            "/outfits/mannequin-tryon",
            json={"item_ids": [self.male_kurta_id, self.jeans_id]},
            headers=self._headers(self.token_a),
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["status"], "needs_gender_selection")
        self.assertIn("mixed", r2.json()["gender_message"].lower())

    def test_05_male_outfit_never_substitutes_female_mannequin(self) -> None:
        # Inferred male
        r1 = self.client.post(
            "/outfits/mannequin-tryon",
            json={"item_ids": [self.male_kurta_id, self.neutral_pants_id]},
            headers=self._headers(self.token_a),
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["status"], "male_mannequin_unavailable")
        self.assertEqual(r1.json()["mannequin_gender"], "male")
        self.assertIsNone(r1.json()["image_url"])

        # Explicit male override on neutral outfit
        r2 = self.client.post(
            "/outfits/mannequin-tryon",
            json={"item_ids": [self.neutral_top_id, self.neutral_pants_id], "gender": "male"},
            headers=self._headers(self.token_a),
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["status"], "male_mannequin_unavailable")
        self.assertEqual(r2.json()["mannequin_gender"], "male")

    def test_06_worker_unconfigured_returns_unavailable_without_leaking_paths(self) -> None:
        with patch.dict(os.environ, {"VTON_WORKER_URL": "", "VTON_WORKER_TOKEN": "super-secret-token"}):
            r = self.client.post(
                "/outfits/mannequin-tryon",
                json={"item_ids": [self.shirt_id, self.jeans_id]},
                headers=self._headers(self.token_a),
            )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "unavailable")
        serialized = json.dumps(body)
        self.assertNotIn("super-secret-token", serialized)
        self.assertNotIn(str(self.tmp_path), serialized)

    def test_07_full_async_stage3_order_exclusion_cache_and_owner_scoping(self) -> None:
        called_categories: list[str] = []

        def fake_step_runner(*, person_image_bytes, garment_image_bytes, category, num_timesteps, seed):
            called_categories.append(category)
            time.sleep(0.03)
            return _make_png((180, 190, 210), (96, 128))

        # Submit out-of-order with scarf (ModelLabel="dupattas") and shoes mixed in
        with patch.dict(os.environ, {"VTON_WORKER_URL": "http://mock-gpu:8001"}):
            with patch.object(vton_service, "call_vton_worker_step", side_effect=fake_step_runner):
                r = self.client.post(
                    "/outfits/mannequin-tryon",
                    json={"item_ids": [self.jacket_id, self.shoes_id, self.jeans_id, self.scarf_id, self.shirt_id]},
                    headers=self._headers(self.token_a),
                )
                self.assertEqual(r.status_code, 202, r.text)
                initial = r.json()
                self.assertIn(initial["status"], ("queued", "running"))
                self.assertEqual(initial["mannequin_gender"], "female")
                self.assertEqual(initial["gender_source"], "inferred")
                # Must follow Stage 3 winning P3 order: base_top -> bottoms -> outerwear
                self.assertEqual(
                    [s["role"] for s in initial["pipeline_steps"]],
                    ["base_top", "bottoms", "outerwear"],
                )
                self.assertEqual(
                    [s["item_id"] for s in initial["pipeline_steps"]],
                    [self.shirt_id, self.jeans_id, self.jacket_id],
                )
                excluded_ids = {e["item_id"] for e in initial["excluded_items"]}
                self.assertEqual(excluded_ids, {self.shoes_id, self.scarf_id})

                # Duplicate in-flight request returns SAME job_id (no duplicate GPU job)
                r_dup = self.client.post(
                    "/outfits/mannequin-tryon",
                    json={"item_ids": [self.shirt_id, self.jeans_id, self.jacket_id, self.shoes_id, self.scarf_id]},
                    headers=self._headers(self.token_a),
                )
                self.assertIn(r_dup.status_code, (200, 202))
                if r_dup.json()["status"] in ("queued", "running"):
                    self.assertEqual(r_dup.json()["job_id"], initial["job_id"])

                done = self._poll_until_done(self.token_a, initial["job_id"])

        self.assertEqual(done["status"], "completed")
        self.assertEqual(called_categories, ["tops", "bottoms", "tops"])
        self.assertIsNotNone(done["image_url"])

        # Owner can fetch image; Bob gets 404 on BOTH job and image
        img_path = done["image_url"].split("/outfits/mannequin-tryon")[-1]
        img_ok = self.client.get(f"/outfits/mannequin-tryon{img_path}", headers=self._headers(self.token_a))
        self.assertEqual(img_ok.status_code, 200)
        self.assertEqual(img_ok.headers["content-type"], "image/jpeg")

        bob_job = self.client.get(f"/outfits/mannequin-tryon/jobs/{initial['job_id']}", headers=self._headers(self.token_b))
        self.assertEqual(bob_job.status_code, 404)
        bob_img = self.client.get(f"/outfits/mannequin-tryon{img_path}", headers=self._headers(self.token_b))
        self.assertEqual(bob_img.status_code, 404)

        # Second request hits disk cache immediately with ZERO extra GPU calls
        called_categories.clear()
        with patch.dict(os.environ, {"VTON_WORKER_URL": "http://mock-gpu:8001"}):
            with patch.object(vton_service, "call_vton_worker_step", side_effect=fake_step_runner):
                r_cached = self.client.post(
                    "/outfits/mannequin-tryon",
                    json={"item_ids": [self.shirt_id, self.jeans_id, self.jacket_id]},
                    headers=self._headers(self.token_a),
                )
        self.assertEqual(r_cached.status_code, 200)
        self.assertTrue(r_cached.json()["cached"])
        self.assertEqual(r_cached.json()["status"], "completed")
        self.assertEqual(called_categories, [])

    def test_08_job_status_recoverable_across_backend_restart(self) -> None:
        # Write a simulated pre-restart running job JSON with NO active thread in _ACTIVE_JOB_IDS
        fake_job_id = "vton_restarttest01"
        self.vton_jobs.mkdir(parents=True, exist_ok=True)
        (self.vton_jobs / f"{fake_job_id}.json").write_text(
            json.dumps({
                "job_id": fake_job_id,
                "user_id": self.user_a_id,
                "cache_key": "deadbeef",
                "expected_image_filename": f"{self.user_a_id}-nonexistent.jpg",
                "image_filename": None,
                "status": "running",
                "cached": False,
                "mannequin_gender": "female",
                "gender_source": "inferred",
                "pipeline_steps": [],
                "included_item_ids": [self.shirt_id],
                "excluded_items": [],
                "progress_step": 1,
                "progress_total": 2,
                "progress_message": "Step 1 of 2",
                "created_at": "2026-12-06T00:00:00+00:00",
                "updated_at": "2026-12-06T00:00:00+00:00",
            }),
            encoding="utf-8",
        )
        r = self.client.get(f"/outfits/mannequin-tryon/jobs/{fake_job_id}", headers=self._headers(self.token_a))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "failed")
        self.assertIn("restarted", r.json()["error"].lower())

    def test_09_worker_failure_sanitized_no_secret_leak(self) -> None:
        def failing_runner(**_kwargs):
            raise vton_service.WorkerUnavailableError("Could not reach the mannequin try-on GPU service.")

        with patch.dict(os.environ, {"VTON_WORKER_URL": "http://secret-gpu-host:8001", "VTON_WORKER_TOKEN": "tok-xyz"}):
            with patch.object(vton_service, "call_vton_worker_step", side_effect=failing_runner):
                r = self.client.post(
                    "/outfits/mannequin-tryon",
                    json={"item_ids": [self.neutral_top_id], "gender": "female"},
                    headers=self._headers(self.token_a),
                )
                self.assertEqual(r.status_code, 202)
                done = self._poll_until_done(self.token_a, r.json()["job_id"])

        self.assertEqual(done["status"], "unavailable")
        raw = json.dumps(done)
        self.assertNotIn("secret-gpu-host", raw)
        self.assertNotIn("tok-xyz", raw)
        self.assertNotIn(str(self.tmp_path), raw)

    def test_10_independent_vton_worker_app_auth_and_mocked_step(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "vton_worker"))
        with patch.dict(os.environ, {"VTON_PRELOAD": "0", "VTON_WORKER_TOKEN": "worker-secret-123"}):
            import server as worker_server  # noqa: E402

            worker_client = TestClient(worker_server.app)

            # Missing or wrong token rejected
            self.assertEqual(worker_client.get("/health").status_code, 401)
            self.assertEqual(
                worker_client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code,
                403,
            )
            ok_health = worker_client.get("/health", headers={"Authorization": "Bearer worker-secret-123"})
            self.assertEqual(ok_health.status_code, 200)

            # Mock TryOnPipeline on /v1/tryon-step (zero GPU, zero weights)
            class FakePipeline:
                inference_dtype = "torch.float16"

                def __call__(self, *, person_image, garment_image, category, **_kwargs):
                    return SimpleNamespace(images=[Image.new("RGB", (64, 96), (200, 180, 170))])

            with patch.object(worker_server, "_ensure_pipeline_loaded", return_value=FakePipeline()):
                resp = worker_client.post(
                    "/v1/tryon-step",
                    headers={"Authorization": "Bearer worker-secret-123"},
                    json={
                        "person_image_b64": base64.b64encode(_make_png((240, 240, 240))).decode("ascii"),
                        "garment_image_b64": base64.b64encode(_make_png((220, 180, 190))).decode("ascii"),
                        "category": "tops",
                        "num_timesteps": 30,
                        "seed": 42,
                    },
                )
            self.assertEqual(resp.status_code, 200, resp.text)
            body = resp.json()
            self.assertEqual(body["width"], 64)
            self.assertEqual(body["height"], 96)
            self.assertEqual(body["dtype"], "torch.float16")
            decoded = Image.open(io.BytesIO(base64.b64decode(body["image_b64"])))
            self.assertEqual(decoded.size, (64, 96))


if __name__ == "__main__":
    unittest.main()
