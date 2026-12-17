"""End-to-end API tests: register/login, wardrobe CRUD, privacy between users,
compatibility gating, recommendations, feedback and inspiration.

Runs against an in-memory SQLite database (stand-in for SQL Server) with the
heavy ML pieces (CLIP, rembg) replaced by deterministic fakes, so it needs no
GPU, model download or SQL Server. Run from the backend folder:

    python -m unittest discover -s tests -v
"""
import io
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "ml"))
os.environ.setdefault("SECRET_KEY", "test-secret-key-for-unit-tests")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from sqlalchemy import create_engine, event  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import database  # noqa: E402
import models.clothing  # noqa: E402,F401
import models.feedback  # noqa: E402,F401
import models.outfit  # noqa: E402,F401
import models.planner  # noqa: E402,F401
import models.user  # noqa: E402,F401
from models.clothing import ClothingCategory  # noqa: E402
from models.feedback import (  # noqa: E402
    ItemPreferenceFeedback,
    OccasionFeedback,
    OutfitFeedback,
)
from models.user import User  # noqa: E402
from inference.recommendation import WardrobeItem, match_inspiration  # noqa: E402
from inference.inspiration_features import InspirationFeatures  # noqa: E402

CATEGORIES = [
    "Tops", "Bottoms", "Dresses", "Outerwear", "Shoes", "Bags", "Accessories",
    "Kurti", "Kameez", "Shalwar", "Dupatta", "Shalwar Kameez", "Lehenga",
]  # model-only categories such as Saree are created on demand


def _png(color) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _transparent_garment():
    image = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((8, 4, 23, 27), fill=(30, 60, 200, 255))
    return image


def _fake_embeddings(paths):
    # Embedding derived from the image's colour so similar colours are similar.
    vectors = []
    for path in paths:
        with Image.open(path) as image:
            r, g, b = image.convert("RGB").getpixel((0, 0))
        vector = np.zeros(512, dtype=np.float32)
        vector[:3] = (r + 1, g + 1, b + 1)
        vectors.append(vector / np.linalg.norm(vector))
    return np.stack(vectors)


def _fake_colors(paths, cutout_paths=None):
    records = []
    for path in paths:
        with Image.open(path) as image:
            r, g, b = image.convert("RGB").getpixel((0, 0))
        records.append({
            "color_1_hex": f"#{r:02X}{g:02X}{b:02X}",
            "color_1_name": "Test",
            "color_source": "foreground_mask",
            "color_warning": None,
        })
    return records


def _fake_text(prompts):
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1.0
    return np.stack([vector for _ in prompts])


class ApiFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )

        @event.listens_for(engine, "connect")
        def _sqlite_setup(dbapi_connection, _record):
            dbapi_connection.execute("ATTACH DATABASE ':memory:' AS dbo")
            dbapi_connection.create_function(
                "getdate", 0, lambda: "2026-12-04 12:00:00"
            )

        database.Base.metadata.create_all(engine)
        Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
        cls.TestSession = Session
        with Session() as db:
            db.add_all(ClothingCategory(CategoryName=name) for name in CATEGORIES)
            db.commit()
            cls.category_ids = {
                c.CategoryName: c.CategoryId for c in db.query(ClothingCategory).all()
            }

        def override_get_db():
            db = Session()
            try:
                yield db
            finally:
                db.close()

        import security
        import routers.auth as auth_router
        import routers.clothing as clothing_router
        import routers.outfits as outfits_router
        import routers.recommendations as rec_router

        upload_dir = Path(cls.tmp.name)
        (upload_dir / "cutouts").mkdir()
        cls.patches = [
            patch.object(clothing_router, "UPLOAD_DIRECTORY", upload_dir),
            patch.object(clothing_router, "CUTOUT_DIRECTORY", upload_dir / "cutouts"),
            patch.object(outfits_router, "UPLOAD_DIRECTORY", upload_dir),
            patch.object(rec_router, "UPLOAD_DIRECTORY", upload_dir),
            patch.object(rec_router, "CUTOUT_DIRECTORY", upload_dir / "cutouts"),
            patch.object(rec_router, "FEATURE_CACHE_DIRECTORY", upload_dir / "features"),
            patch("inference.clip_inference.extract_clip_embeddings", _fake_embeddings),
            patch("inference.clip_inference.extract_text_embeddings", _fake_text),
            patch("inference.color_inference.extract_dominant_color_records", _fake_colors),
            patch("inference.outfit_service.extract_clip_embeddings", _fake_embeddings),
            patch("inference.outfit_service.extract_dominant_color_records", _fake_colors),
        ]
        for active in cls.patches:
            active.start()

        from main import app

        app.dependency_overrides[security.get_db] = override_get_db
        app.dependency_overrides[auth_router.get_db] = override_get_db
        cls.client = TestClient(app)

        cls.alice = cls._register("Alice Test", "alice@example.com")
        cls.bob = cls._register("Bob Test", "bob@example.com")

    @classmethod
    def tearDownClass(cls):
        for active in cls.patches:
            active.stop()
        cls.tmp.cleanup()

    @classmethod
    def _register(cls, name, email):
        password = "CorrectHorse9"
        response = cls.client.post(
            "/auth/register",
            json={"FullName": name, "Email": email, "Password": password},
        )
        assert response.status_code == 201, response.text
        response = cls.client.post(
            "/auth/login", json={"Email": email, "Password": password}
        )
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def _add(self, headers, category, color, name=None, color_label=None, style=None):
        data = {
            "category_id": str(self.category_ids[category]),
            "item_name": name or category,
        }
        if color_label is not None:
            data["color"] = color_label
        if style is not None:
            data["style"] = style
        response = self.client.post(
            "/clothing",
            headers=headers,
            data=data,
            files={"image": (f"{category}.png", _png(color), "image/png")},
        )
        self.assertEqual(201, response.status_code, response.text)
        return response.json()["ItemId"]

    # --- auth -------------------------------------------------------------
    def test_login_rejects_wrong_password_and_duplicate_email(self):
        response = self.client.post(
            "/auth/login", json={"Email": "alice@example.com", "Password": "wrong-pass1"}
        )
        self.assertEqual(401, response.status_code)
        response = self.client.post(
            "/auth/register",
            json={"FullName": "Alice", "Email": "alice@example.com", "Password": "Another99x"},
        )
        self.assertGreaterEqual(response.status_code, 400)
        self.assertIn(self.client.get("/clothing").status_code, (401, 403))

    # --- wardrobe CRUD + privacy -----------------------------------------
    def test_wardrobe_crud_and_privacy(self):
        item_id = self._add(self.alice, "Tops", (200, 30, 30), "Red Shirt")
        own = self.client.get("/clothing", headers=self.alice).json()
        self.assertIn(item_id, [i["ItemId"] for i in own])

        bob_view = self.client.get("/clothing", headers=self.bob).json()
        self.assertNotIn(item_id, [i["ItemId"] for i in bob_view])
        self.assertEqual(404, self.client.get(f"/clothing/{item_id}", headers=self.bob).status_code)
        self.assertEqual(404, self.client.delete(f"/clothing/{item_id}", headers=self.bob).status_code)
        response = self.client.put(
            f"/clothing/{item_id}", headers=self.bob, data={"item_name": "Hacked"}
        )
        self.assertEqual(404, response.status_code)

        response = self.client.put(
            f"/clothing/{item_id}", headers=self.alice, data={"item_name": "Crimson Shirt"}
        )
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("Crimson Shirt", response.json()["ItemName"])

        self.assertEqual(204, self.client.delete(f"/clothing/{item_id}", headers=self.alice).status_code)
        self.assertEqual(404, self.client.get(f"/clothing/{item_id}", headers=self.alice).status_code)

    def test_laundry_status_persistence_privacy_and_recommendation_exclusion(self):
        headers = self._register(
            "Laundry Test",
            f"laundry-{os.getpid()}@example.com",
        )
        item_id = self._add(headers, "Tops", (40, 100, 160), "Laundry Shirt")
        initial = self.client.get(f"/clothing/{item_id}", headers=headers)
        self.assertEqual(200, initial.status_code)
        self.assertFalse(initial.json()["IsInLaundry"])

        marked = self.client.patch(
            f"/clothing/{item_id}/laundry-status",
            headers=headers,
            json={"isInLaundry": True},
        )
        self.assertEqual(200, marked.status_code, marked.text)
        self.assertTrue(marked.json()["IsInLaundry"])
        self.assertEqual(
            404,
            self.client.patch(
                f"/clothing/{item_id}/laundry-status",
                headers=self.bob,
                json={"isInLaundry": False},
            ).status_code,
        )

        saved = self.client.post(
            "/outfits/",
            headers=headers,
            json={
                "outfit_name": "Laundry warning test",
                "occasions": ["Casual"],
                "description": "",
                "is_favorite": False,
                "item_ids": [item_id],
            },
        )
        self.assertEqual(201, saved.status_code, saved.text)
        self.assertTrue(saved.json()["Items"][0]["IsInLaundry"])
        assignment = self.client.put(
            "/planner/dates/2026-12-13",
            headers=headers,
            json={"outfit_id": saved.json()["OutfitId"]},
        )
        self.assertEqual(200, assignment.status_code, assignment.text)

        recommendations = self.client.post(
            "/recommendations",
            headers=headers,
            json={},
        )
        self.assertEqual(200, recommendations.status_code, recommendations.text)
        self.assertEqual([], recommendations.json()["recommendations"])
        self.assertIn(item_id, recommendations.json()["skipped_item_ids"])
        stylist = self.client.post(
            "/assistant/style",
            headers=headers,
            json={"text": "Casual outfit"},
        )
        self.assertEqual(200, stylist.status_code, stylist.text)
        self.assertEqual([], stylist.json()["recommendations"])
        inspiration = self.client.post(
            "/recommendations/inspiration",
            headers=headers,
            files={"image": ("inspiration.png", _png((120, 80, 40)), "image/png")},
        )
        self.assertEqual(200, inspiration.status_code, inspiration.text)
        self.assertIn("In Laundry", inspiration.json()["message"])

        generated = self.client.post(
            "/outfits/generate",
            headers=headers,
            json={"selected_item_ids": [item_id]},
        )
        self.assertEqual(422, generated.status_code)
        self.assertIn("in Laundry", generated.json()["detail"])
        ai_edit = self.client.post(
            "/outfits/ai-edit",
            headers=headers,
            json={
                "current_item_ids": [item_id],
                "instruction": "Make it more formal",
            },
        )
        self.assertEqual(422, ai_edit.status_code)
        self.assertIn("in Laundry", ai_edit.json()["detail"])

        available = self.client.patch(
            f"/clothing/{item_id}/laundry-status",
            headers=headers,
            json={"isInLaundry": False},
        )
        self.assertEqual(200, available.status_code, available.text)
        self.assertFalse(available.json()["IsInLaundry"])
        saved_again = self.client.get(
            f"/outfits/{saved.json()['OutfitId']}",
            headers=headers,
        )
        self.assertEqual(200, saved_again.status_code, saved_again.text)
        self.assertFalse(saved_again.json()["Items"][0]["IsInLaundry"])

    def test_saved_outfits_round_trip_multiple_or_no_accessories(self):
        headers = self._register(
            "Accessory Round Trip",
            f"accessory-round-trip-{os.getpid()}@example.com",
        )
        top_id = self._add(headers, "Tops", (35, 55, 85), "Navy top")
        bottom_id = self._add(headers, "Bottoms", (25, 25, 25), "Black trousers")
        bag_id = self._add(headers, "Bags", (90, 65, 40), "Brown handbag")
        scarf_id = self._add(headers, "Dupatta", (220, 220, 210), "Ivory scarf")
        glasses_id = self._add(headers, "Accessories", (45, 45, 45), "Black glasses")
        shoes_id = self._add(headers, "Shoes", (35, 35, 35), "Black shoes")
        all_ids = [top_id, bottom_id, bag_id, scarf_id, glasses_id, shoes_id]

        created = self.client.post(
            "/outfits/",
            headers=headers,
            json={
                "outfit_name": "Multi-accessory look",
                "occasions": ["Casual"],
                "description": "",
                "is_favorite": False,
                "item_ids": all_ids,
            },
        )
        self.assertEqual(201, created.status_code, created.text)
        outfit_id = created.json()["OutfitId"]
        self.assertEqual(set(all_ids), {
            item["ItemId"] for item in created.json()["Items"]
        })

        reloaded = self.client.get(f"/outfits/{outfit_id}", headers=headers)
        self.assertEqual(200, reloaded.status_code, reloaded.text)
        self.assertEqual(set(all_ids), {
            item["ItemId"] for item in reloaded.json()["Items"]
        })

        remaining_ids = [top_id, bottom_id, bag_id, glasses_id, shoes_id]
        updated = self.client.put(
            f"/outfits/{outfit_id}",
            headers=headers,
            json={
                "outfit_name": "Multi-accessory look",
                "occasions": ["Casual"],
                "description": "",
                "is_favorite": False,
                "item_ids": remaining_ids,
            },
        )
        self.assertEqual(200, updated.status_code, updated.text)
        self.assertEqual(set(remaining_ids), {
            item["ItemId"] for item in updated.json()["Items"]
        })

        no_accessories = self.client.post(
            "/outfits/",
            headers=headers,
            json={
                "outfit_name": "Simple look",
                "occasions": ["Casual"],
                "description": "",
                "is_favorite": False,
                "item_ids": [top_id, bottom_id],
            },
        )
        self.assertEqual(201, no_accessories.status_code, no_accessories.text)
        no_accessories_reload = self.client.get(
            f"/outfits/{no_accessories.json()['OutfitId']}",
            headers=headers,
        )
        self.assertEqual(200, no_accessories_reload.status_code)
        self.assertEqual(
            {top_id, bottom_id},
            {item["ItemId"] for item in no_accessories_reload.json()["Items"]},
        )

    def test_suggestions_respect_season_and_laundry_filters(self):
        headers = self._register(
            "Seasonal Suggestions",
            f"seasonal-suggestions-{os.getpid()}@example.com",
        )
        summer_top = self._add(headers, "Tops", (200, 30, 30), "Summer shirt")
        available_top = self._add(headers, "Tops", (30, 60, 200), "Available shirt")
        winter_bottom = self._add(headers, "Bottoms", (20, 20, 20), "Winter trousers")
        laundry_bottom = self._add(headers, "Bottoms", (245, 245, 240), "Laundry trousers")

        for item_id, season in (
            (summer_top, "summer"),
            (winter_bottom, "winter"),
            (laundry_bottom, "winter"),
        ):
            updated = self.client.put(
                f"/clothing/{item_id}",
                headers=headers,
                data={"season": season},
            )
            self.assertEqual(200, updated.status_code, updated.text)
        marked = self.client.patch(
            f"/clothing/{laundry_bottom}/laundry-status",
            headers=headers,
            json={"isInLaundry": True},
        )
        self.assertEqual(200, marked.status_code, marked.text)

        response = self.client.post(
            "/recommendations",
            headers=headers,
            json={"season": "winter", "piece_counts": [2], "max_results": 10},
        )
        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertTrue(body["recommendations"])
        self.assertTrue(all(
            set(entry["item_ids"]) <= {available_top, winter_bottom}
            for entry in body["recommendations"]
        ))
        self.assertIn(summer_top, body["skipped_item_ids"])
        self.assertIn(laundry_bottom, body["skipped_item_ids"])

    def test_cutout_endpoint_replaces_opaque_cached_image(self):
        import routers.clothing as clothing_router

        item_id = self._add(self.alice, "Tops", (200, 30, 30), "Cached Shirt")
        item = self.client.get(f"/clothing/{item_id}", headers=self.alice).json()
        source_path = Path(self.tmp.name) / item["ImagePath"].rsplit("/", maxsplit=1)[-1]
        source_bytes = source_path.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        cached_path = Path(self.tmp.name) / "cutouts" / f"{item_id}-{source_hash}.png"
        cached_path.write_bytes(_png((200, 30, 30)))

        isolated = _transparent_garment()
        isolated_bytes = io.BytesIO()
        isolated.save(isolated_bytes, format="PNG")
        remove = unittest.mock.Mock(return_value=isolated_bytes.getvalue())
        with (
            patch.dict(sys.modules, {"rembg": SimpleNamespace(remove=remove)}),
            patch.object(clothing_router, "_background_removal_session", return_value=object()),
        ):
            response = self.client.get(
                f"/clothing/{item_id}/cutout", headers=self.alice
            )

        self.assertEqual(200, response.status_code, response.text)
        remove.assert_called_once()
        with Image.open(io.BytesIO(response.content)) as result:
            alpha = result.convert("RGBA").getchannel("A")
            self.assertLess(alpha.getextrema()[0], 255)
            self.assertGreater(alpha.getextrema()[1], 0)

    def test_other_users_items_cannot_be_used(self):
        mine = self._add(self.alice, "Tops", (10, 10, 200))
        theirs = self._add(self.bob, "Bottoms", (10, 10, 210))
        for path, body in [
            ("/outfits/compatibility", {"item_ids": [mine, theirs]}),
            ("/outfits/", {"outfit_name": "x", "occasions": ["Casual"], "item_ids": [mine, theirs]}),
            ("/recommendations/feedback", {"item_ids": [mine, theirs], "liked": True}),
        ]:
            with self.subTest(path=path):
                response = self.client.post(path, headers=self.alice, json=body)
                self.assertEqual(422, response.status_code, response.text)

    # --- compatibility gating -------------------------------------------
    def test_invalid_structure_never_returns_positive_score(self):
        dress = self._add(self.alice, "Dresses", (240, 200, 210))
        jeans = self._add(self.alice, "Bottoms", (40, 60, 140))
        with patch(
            "inference.outfit_service.predict",
            return_value={"compatibility_class": 1, "score": 0.97},
        ):
            response = self.client.post(
                "/outfits/compatibility", headers=self.alice,
                json={"item_ids": [dress, jeans]},
            )
        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertEqual("invalid_structure", body["final_assessment"]["status"])
        self.assertFalse(body["final_assessment"]["is_compatible"])
        self.assertEqual(0, body["compatibility_class"])
        self.assertEqual(0.0, body["score"])

    # --- recommendations / feedback / inspiration -------------------------
    def test_ask_stylist(self):
        headers = self._register("Dua Test", "dua@example.com")
        empty = self.client.post("/assistant/style", headers=headers, json={"text": "mehndi pe jana hai"})
        self.assertEqual(200, empty.status_code, empty.text)
        self.assertIn("empty", empty.json()["reply"].lower())
        self.assertIn("Mehndi", empty.json()["understood"])

        top = self._add(headers, "Tops", (250, 250, 250))
        jeans = self._add(headers, "Bottoms", (30, 50, 120), name="Blue jeans")
        trousers = self._add(headers, "Bottoms", (20, 20, 20), name="Black trousers")
        response = self.client.post(
            "/assistant/style", headers=headers,
            json={"text": "friends ke saath mall ja rahi hoon, jeans nahi"},
        )
        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertIn("No jeans", body["understood"])
        self.assertGreater(len(body["recommendations"]), 0)
        for entry in body["recommendations"]:
            self.assertTrue(set(entry["item_ids"]) <= {top, jeans, trousers})
            self.assertNotIn(jeans, entry["item_ids"])
        custom_text = self.client.post(
            "/assistant/style",
            headers=headers,
            json={"text": "I have a work interview and want a modest navy outfit."},
        )
        self.assertEqual(200, custom_text.status_code, custom_text.text)
        self.assertIn("Work", custom_text.json()["understood"])
        self.assertGreater(len(custom_text.json()["recommendations"]), 0)
        self.assertEqual(
            401, self.client.post("/assistant/style", json={"text": "party"}).status_code
        )

    def test_recommendation_flow(self):
        headers = self._register("Cara Test", "cara@example.com")
        empty = self.client.post("/recommendations", headers=headers, json={}).json()
        self.assertEqual([], empty["recommendations"])
        self.assertIn("empty", empty["message"].lower())

        top = self._add(headers, "Tops", (250, 250, 250))
        partial = self.client.post("/recommendations", headers=headers, json={}).json()
        self.assertEqual([], partial["recommendations"])
        self.assertIn("bottom", partial["message"].lower())

        jeans = self._add(headers, "Bottoms", (30, 50, 120))
        shalwar = self._add(headers, "Shalwar", (240, 240, 235))
        kameez = self._add(headers, "Kameez", (20, 120, 60))
        shoes = self._add(headers, "Shoes", (90, 60, 30))
        dress = self._add(headers, "Dresses", (220, 120, 160))
        owned = {top, jeans, shalwar, kameez, shoes, dress}

        response = self.client.post(
            "/recommendations", headers=headers, json={"max_results": 6}
        )
        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertGreater(len(body["recommendations"]), 0)
        for entry in body["recommendations"]:
            self.assertTrue(set(entry["item_ids"]) <= owned)
            self.assertIn(entry["piece_count"], (2, 3, 4))
            self.assertFalse({dress} < set(entry["item_ids"]) and {top, jeans} & set(entry["item_ids"]))

        first = body["recommendations"][0]["item_ids"]
        response = self.client.post(
            "/recommendations/feedback", headers=headers,
            json={"item_ids": first, "liked": False},
        )
        self.assertEqual(200, response.status_code, response.text)
        persisted = self.client.get("/recommendations/feedback", headers=headers)
        self.assertEqual(200, persisted.status_code, persisted.text)
        self.assertIn(
            {"item_ids": sorted(first), "action": "dislike", "occasion": None},
            persisted.json()["feedback"],
        )
        again = self.client.post(
            "/recommendations", headers=headers, json={"max_results": 20}
        ).json()
        self.assertNotIn(
            set(first),
            [set(entry["item_ids"]) for entry in again["recommendations"]],
        )
        self.assertNotEqual(
            set(first),
            set(again["recommendations"][0]["item_ids"]),
            "The exact disliked outfit should no longer lead neutral valid alternatives.",
        )
        self.assertEqual(
            len(again["recommendations"]),
            len({frozenset(entry["item_ids"]) for entry in again["recommendations"]}),
        )
        with self.TestSession() as db:
            feedback_row = db.query(OutfitFeedback).filter(
                OutfitFeedback.ItemKey == ",".join(map(str, sorted(first))),
            ).one()
            self.assertFalse(feedback_row.Liked)

        # Bob's feedback endpoint can't see/clear Cara's dislikes.
        self.assertEqual(204, self.client.delete("/recommendations/feedback", headers=self.bob).status_code)
        still = self.client.post(
            "/recommendations", headers=headers, json={"max_results": 20}
        ).json()
        self.assertNotIn(
            set(first),
            [set(entry["item_ids"]) for entry in still["recommendations"]],
        )

        festive = self.client.post(
            "/recommendations", headers=headers,
            json={"occasion": "Festive", "piece_counts": [2]},
        ).json()
        self.assertEqual("Festive", festive["occasion"])
        self.assertTrue(all(r["piece_count"] == 2 for r in festive["recommendations"]))

        query_embedding = np.zeros(512, dtype=np.float32)
        query_embedding[0] = 1.0
        features = InspirationFeatures(
            embeddings={
                "whole": query_embedding,
                "upper": query_embedding,
                "lower": query_embedding,
            },
            palettes={
                "whole": ("#F8F8F8",),
                "upper": ("#F8F8F8",),
                "lower": ("#1E3278",),
            },
            silhouette="separates",
            palette_weights={
                "whole": (1.0,),
                "upper": (1.0,),
                "lower": (1.0,),
            },
        )
        with patch(
            "inference.inspiration_features.extract_inspiration_features",
            return_value=features,
        ):
            response = self.client.post(
                "/recommendations/inspiration", headers=headers,
                files={"image": ("look.png", _png((248, 248, 248)), "image/png")},
            )
        self.assertEqual(200, response.status_code, response.text)
        result = response.json()
        tops_group = next(g for g in result["groups"] if g["category"] == "tops")
        self.assertEqual(top, tops_group["matches"][0]["item_id"])
        self.assertTrue(set(result["suggested_outfit_item_ids"]) <= owned)

        # Custom occasion + "not suitable for this occasion" feedback.
        custom = self.client.post(
            "/recommendations", headers=headers, json={"occasion": "Mehndi night"}
        )
        self.assertEqual(200, custom.status_code, custom.text)
        self.assertEqual("Mehndi night", custom.json()["occasion"])
        if custom.json()["recommendations"]:
            target = custom.json()["recommendations"][0]
            response = self.client.post(
                "/recommendations/feedback", headers=headers,
                json={"item_ids": list(reversed(target["item_ids"])),
                      "action": "not_for_occasion",
                      "occasion": "  mehndi   night ", "template": target["template"],
                      "style": target["style"]},
            )
            self.assertEqual(200, response.status_code, response.text)
            again = self.client.post(
                "/recommendations", headers=headers, json={"occasion": "MEHNDI NIGHT"}
            ).json()
            self.assertNotIn(target["item_ids"], [r["item_ids"] for r in again["recommendations"]])
            persisted = self.client.get("/recommendations/feedback", headers=headers)
            self.assertIn(
                {
                    "item_ids": sorted(target["item_ids"]),
                    "action": "not_for_occasion",
                    "occasion": "mehndi night",
                },
                persisted.json()["feedback"],
            )
        missing = self.client.post(
            "/recommendations/feedback", headers=headers,
            json={"item_ids": first, "action": "not_for_occasion"},
        )
        self.assertEqual(422, missing.status_code)

        bad = self.client.post(
            "/recommendations", headers=headers, json={"piece_counts": [5]}
        )
        self.assertEqual(422, bad.status_code)

    def test_a_sole_disliked_outfit_stays_excluded_across_requests_and_users(self):
        headers = self._register("Persistent Dislike", "persistent-dislike@example.com")
        other_headers = self._register("Other Dislike User", "other-dislike@example.com")
        top_id = self._add(headers, "Tops", (180, 70, 90), "Formal top", style="formal")
        bottom_id = self._add(
            headers, "Bottoms", (35, 40, 50), "Formal trousers", style="formal"
        )
        other_top_id = self._add(
            other_headers, "Tops", (180, 70, 90), "Formal top", style="formal"
        )
        other_bottom_id = self._add(
            other_headers, "Bottoms", (35, 40, 50), "Formal trousers", style="formal"
        )
        request = {"piece_counts": [2], "max_results": 5}

        initial = self.client.post(
            "/recommendations", headers=headers, json=request
        )
        self.assertEqual(200, initial.status_code, initial.text)
        self.assertEqual([[top_id, bottom_id]], [
            sorted(entry["item_ids"])
            for entry in initial.json()["recommendations"]
        ])
        saved = self.client.post(
            "/recommendations/feedback",
            headers=headers,
            json={
                "item_ids": [top_id, bottom_id],
                "action": "dislike",
            },
        )
        self.assertEqual(200, saved.status_code, saved.text)

        after = self.client.post("/recommendations", headers=headers, json=request)
        self.assertEqual(200, after.status_code, after.text)
        self.assertEqual([], after.json()["recommendations"])
        self.assertFalse(after.json()["has_more"])
        persisted = self.client.get("/recommendations/feedback", headers=headers)
        self.assertIn(
            {"item_ids": [top_id, bottom_id], "action": "dislike", "occasion": None},
            persisted.json()["feedback"],
        )

        other = self.client.post(
            "/recommendations", headers=other_headers, json=request
        )
        self.assertEqual(200, other.status_code, other.text)
        self.assertIn(
            {other_top_id, other_bottom_id},
            [set(entry["item_ids"]) for entry in other.json()["recommendations"]],
        )
        still_excluded = self.client.post(
            "/recommendations", headers=headers, json=request
        )
        self.assertEqual([], still_excluded.json()["recommendations"])

    def test_inspiration_api_matches_separated_photo_regions(self):
        headers = self._register("Inspiration Regions", "inspiration-regions@example.com")
        top_light = self._add(headers, "Tops", (245, 245, 240), name="Ivory top")
        bottom_blue = self._add(headers, "Bottoms", (25, 55, 150), name="Blue jeans")
        top_red = self._add(headers, "Tops", (200, 30, 40), name="Red top")
        bottom_green = self._add(headers, "Bottoms", (30, 180, 40), name="Green trousers")

        def vector(index):
            output = np.zeros(512, dtype=np.float32)
            output[index] = 1.0
            return output

        wardrobe = [
            WardrobeItem(top_light, "Tops", "Ivory top", vector(1), "#F5F5F0"),
            WardrobeItem(bottom_blue, "Bottoms", "Blue jeans", vector(2), "#193796"),
            WardrobeItem(top_red, "Tops", "Red top", vector(3), "#C81E28"),
            WardrobeItem(bottom_green, "Bottoms", "Green trousers", vector(4), "#1EB428"),
        ]
        features = InspirationFeatures(
            embeddings={
                "whole": vector(0),
                "upper": vector(1),
                "lower": vector(2),
            },
            palettes={
                "whole": ("#F5F5F0", "#193796"),
                "upper": ("#F5F5F0",),
                "lower": ("#193796",),
            },
            palette_names={
                "whole": ("White", "Blue"),
                "upper": ("White",),
                "lower": ("Blue",),
            },
            silhouette="separates",
            palette_weights={
                "whole": (0.5, 0.5),
                "upper": (1.0,),
                "lower": (1.0,),
            },
            layering_slots=("outerwear",),
        )
        with (
            patch("routers.recommendations._wardrobe_items", return_value=(wardrobe, [])),
            patch(
                "routers.recommendations._inspiration_wardrobe_embeddings",
                side_effect=lambda rows, items: items,
            ) as embed_wardrobe,
            patch("inference.inspiration_features.extract_inspiration_features", return_value=features),
            patch(
                "inference.recommendation.match_inspiration",
                wraps=match_inspiration,
            ) as match_call,
        ):
            response = self.client.post(
                "/recommendations/inspiration",
                headers=headers,
                files={"image": ("separates.png", _png((30, 180, 40)), "image/png")},
            )

        self.assertEqual(200, response.status_code, response.text)
        embed_wardrobe.assert_called_once()
        self.assertEqual(
            features.palette_names,
            match_call.call_args.kwargs["inspiration_region_palette_names"],
        )
        self.assertEqual(
            features.layering_slots,
            match_call.call_args.kwargs["inspiration_layering_slots"],
        )
        body = response.json()
        self.assertEqual(["outerwear"], body["detected_layering_slots"])
        self.assertEqual(["outerwear"], body["missing_layering_slots"])
        self.assertEqual({top_light, bottom_blue}, set(body["suggested_outfit_item_ids"]))
        self.assertTrue(
            set(body["suggested_outfit_item_ids"])
            <= {top_light, bottom_blue, top_red, bottom_green}
        )
        self.assertTrue(all(
            match["similarity"] >= 0.55
            and match["match_type"] == "close_match"
            for group in body["groups"]
            for match in group["matches"]
        ))

    def test_inspiration_embeddings_use_cached_garment_cutouts(self):
        from routers import recommendations
        from inference.recommendation import WardrobeItem
        from ml_gate import file_digest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uploads = root / "uploads"
            cutouts = uploads / "cutouts"
            uploads.mkdir()
            cutouts.mkdir()
            source_path = uploads / "shirt.png"
            Image.new("RGB", (10, 10), (200, 30, 40)).save(source_path)
            digest = file_digest(source_path)
            crop_path = cutouts / f"91-{digest}-crop2.png"
            crop = Image.new("RGBA", (120, 80), (0, 0, 0, 0))
            ImageDraw.Draw(crop).rectangle(
                (30, 10, 89, 69),
                fill=(200, 30, 40, 255),
            )
            crop.save(crop_path)
            crop.close()
            row = SimpleNamespace(
                ItemId=91,
                ImagePath="shirt.png",
                ItemName="Red shirt",
            )
            item = WardrobeItem(
                item_id=91,
                category_name="Tops",
                label="Red shirt",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#C81E28",
            )
            captured = {}

            def fake_embeddings(images, *, preserve_frame, trim_transparent):
                captured["size"] = images[0].size
                captured["preserve_frame"] = preserve_frame
                captured["trim_transparent"] = trim_transparent
                return np.ones((len(images), 512), dtype=np.float32)

            with (
                patch.object(recommendations, "UPLOAD_DIRECTORY", uploads),
                patch.object(recommendations, "CUTOUT_DIRECTORY", cutouts),
                patch(
                    "inference.clip_inference.extract_clip_embeddings_from_images",
                    side_effect=fake_embeddings,
                ),
            ):
                embedded = recommendations._inspiration_wardrobe_embeddings(
                    [(row, "Tops")],
                    [item],
                )

        self.assertEqual((120, 80), captured["size"])
        self.assertTrue(captured["preserve_frame"])
        self.assertTrue(captured["trim_transparent"])
        self.assertEqual(91, embedded[0].item_id)
        self.assertEqual("#C81E28", embedded[0].color_hex)
        self.assertEqual("#C81E28", embedded[0].color_palette_hexes[0])

    def test_inspiration_embeddings_extract_missing_cutout_by_garment_slot(self):
        from routers import recommendations
        from inference.recommendation import WardrobeItem

        with tempfile.TemporaryDirectory() as directory:
            uploads = Path(directory) / "uploads"
            uploads.mkdir()
            source_path = uploads / "shirt.png"
            Image.new("RGB", (10, 10), (200, 30, 40)).save(source_path)
            cutouts = uploads / "cutouts"
            row = SimpleNamespace(
                ItemId=92,
                ImagePath="shirt.png",
                ItemName="Red shirt",
            )
            item = WardrobeItem(
                item_id=92,
                category_name="Shirt",
                label="Red shirt",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#C81E28",
            )
            captured = {}
            cutout = Image.new("RGBA", (40, 60), (200, 30, 40, 255))

            def fake_extract(image_bytes, slot, *, use_ai_fill):
                captured["slot"] = slot
                captured["use_ai_fill"] = use_ai_fill
                return cutout.copy()

            def fake_embeddings(images, *, preserve_frame, trim_transparent):
                captured["image_size"] = images[0].size
                captured["trim_transparent"] = trim_transparent
                return np.ones((len(images), 512), dtype=np.float32)

            try:
                with (
                    patch.object(recommendations, "UPLOAD_DIRECTORY", uploads),
                    patch.object(recommendations, "CUTOUT_DIRECTORY", cutouts),
                    patch(
                        "inference.garment_extraction.extract_garment",
                        side_effect=fake_extract,
                    ),
                    patch(
                        "inference.clip_inference.extract_clip_embeddings_from_images",
                        side_effect=fake_embeddings,
                    ),
                ):
                    recommendations._inspiration_wardrobe_embeddings(
                        [(row, "Shirt")],
                        [item],
                    )
            finally:
                cutout.close()

        self.assertEqual("top", captured["slot"])
        self.assertFalse(captured["use_ai_fill"])
        self.assertEqual((40, 60), captured["image_size"])
        self.assertTrue(captured["trim_transparent"])

    def test_inspiration_api_keeps_exact_palette_match_beyond_first_three_tops(self):
        headers = self._register(
            "Inspiration Palette", "inspiration-palette@example.com"
        )
        top_ids = [
            self._add(headers, "Tops", color, name)
            for name, color in (
                ("Red top", (200, 30, 40)),
                ("Blue top", (34, 68, 136)),
                ("Green top", (34, 136, 68)),
                ("Black shirt", (17, 17, 17)),
            )
        ]
        bottom_id = self._add(headers, "Bottoms", (25, 55, 150), "Blue jeans")

        def vector(index):
            output = np.zeros(512, dtype=np.float32)
            output[index] = 1.0
            return output

        wardrobe = [
            WardrobeItem(
                item_id,
                "Tops",
                name,
                vector(1 if index == 3 else index + 3),
                color,
                style_name="western",
                color_palette_hexes=(color,),
                color_palette_weights=(1.0,),
            )
            for index, (item_id, name, color) in enumerate(zip(
                top_ids,
                ("Red top", "Blue top", "Green top", "Black shirt"),
                ("#C81E28", "#224488", "#228844", "#111111"),
            ))
        ]
        wardrobe[-1] = WardrobeItem(
            top_ids[-1],
            "Shirt",
            "Exact ivory shirt",
            vector(1),
            "#111111",
            color_name="Black",
            db_color="Ivory / black",
            style_name="western",
            color_palette_hexes=("#F5F5F0", "#111111"),
            color_palette_names=("White", "Black"),
            color_palette_rgb=((245, 245, 240), (17, 17, 17)),
            color_palette_weights=(0.85, 0.15),
        )
        wardrobe.append(WardrobeItem(
            bottom_id,
            "Bottoms",
            "Blue jeans",
            vector(2),
            "#193796",
            style_name="western",
            color_palette_hexes=("#193796",),
            color_palette_weights=(1.0,),
        ))
        features = InspirationFeatures(
            embeddings={"whole": vector(0), "upper": vector(1), "lower": vector(2)},
            palettes={"whole": ("#F5F5F0", "#193796"),
                      "upper": ("#F5F5F0",), "lower": ("#193796",)},
            silhouette="separates",
            palette_weights={"upper": (1.0,), "lower": (1.0,)},
            palette_names={"upper": ("White",), "lower": ("Blue",)},
        )
        with (
            patch("routers.recommendations._wardrobe_items", return_value=(wardrobe, [])),
            patch(
                "routers.recommendations._inspiration_wardrobe_embeddings",
                side_effect=lambda rows, items: items,
            ),
            patch(
                "inference.inspiration_features.extract_inspiration_features",
                return_value=features,
            ),
        ):
            response = self.client.post(
                "/recommendations/inspiration",
                headers=headers,
                files={"image": ("palette.png", _png((30, 180, 40)), "image/png")},
            )

        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        tops = next(group for group in body["groups"] if group["category"] == "tops")
        self.assertEqual(top_ids[-1], tops["matches"][0]["item_id"])
        self.assertIn(top_ids[-1], body["suggested_outfit_item_ids"])

    def test_inspiration_api_includes_matching_full_body_finishing_piece(self):
        headers = self._register(
            "Inspiration Finishing", "inspiration-finishing@example.com"
        )
        body_id = self._add(
            headers, "Shalwar Kameez", (136, 143, 133), "Sage shalwar kameez"
        )
        rose_id = self._add(headers, "Dupatta", (190, 115, 125), "Rose dupatta")
        gray_id = self._add(headers, "Dupatta", (136, 143, 133), "Sage dupatta")

        def vector(index):
            output = np.zeros(512, dtype=np.float32)
            output[index] = 1.0
            return output

        wardrobe = [
            WardrobeItem(
                body_id, "Shalwar Kameez", "Sage shalwar kameez",
                vector(0), "#888F85", formality=2,
            ),
            WardrobeItem(
                rose_id, "Dupatta", "Rose dupatta", vector(0), "#BE737D",
                formality=2,
            ),
            WardrobeItem(
                gray_id, "Dupatta", "Sage dupatta", vector(0), "#888F85",
                formality=2,
            ),
        ]
        features = InspirationFeatures(
            embeddings={"whole": vector(0), "finishing": vector(0)},
            palettes={
                "whole": ("#888F85",),
                "finishing": ("#BE737D",),
            },
            silhouette="full_body",
            palette_weights={"whole": (1.0,), "finishing": (1.0,)},
        )
        with (
            patch("routers.recommendations._wardrobe_items", return_value=(wardrobe, [])),
            patch(
                "routers.recommendations._inspiration_wardrobe_embeddings",
                side_effect=lambda rows, items: items,
            ),
            patch(
                "inference.inspiration_features.extract_inspiration_features",
                return_value=features,
            ),
        ):
            response = self.client.post(
                "/recommendations/inspiration",
                headers=headers,
                files={"image": ("full-look.png", _png((136, 143, 133)), "image/png")},
            )

        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(
            {body_id, rose_id},
            set(response.json()["suggested_outfit_item_ids"]),
        )

    def test_legacy_not_for_feedback_matches_canonical_items_and_occasion(self):
        headers = self._register("Legacy Occasion", "legacy-occasion@example.com")
        self._add(headers, "Tops", (245, 245, 240), name="White shirt")
        self._add(headers, "Bottoms", (25, 25, 25), name="Black trousers")
        first = self.client.post(
            "/recommendations", headers=headers,
            json={"occasion": "Casual", "piece_counts": [2]},
        ).json()["recommendations"]
        self.assertTrue(first)
        target = first[0]
        with self.TestSession() as db:
            user = db.query(User).filter(
                User.Email == "legacy-occasion@example.com"
            ).one()
            db.add(OccasionFeedback(
                UserId=user.UserId,
                Occasion=" casual ",
                ItemKey=",".join(str(item_id) for item_id in reversed(target["item_ids"])),
                Suitable=False,
            ))
            db.commit()

        fresh = self.client.post(
            "/recommendations", headers=headers,
            json={"occasion": "CASUAL", "piece_counts": [2]},
        )
        self.assertEqual(200, fresh.status_code, fresh.text)
        self.assertNotIn(
            set(target["item_ids"]),
            [set(entry["item_ids"]) for entry in fresh.json()["recommendations"]],
        )

    def test_casual_recommendations_return_distinct_core_outfits(self):
        headers = self._register("Casual Variety", "casual-variety@example.com")
        top_colors = (
            (210, 35, 45), (35, 90, 180), (35, 135, 75),
            (180, 90, 35), (120, 45, 160), (30, 150, 150),
        )
        bottom_colors = (
            (25, 25, 25), (235, 235, 230), (185, 125, 45),
            (75, 110, 125), (150, 75, 95),
        )
        tops = [
            self._add(headers, "Tops", color, f"Top {index}", f"Color {index}", "casual")
            for index, color in enumerate(top_colors)
        ]
        bottoms = [
            self._add(headers, "Bottoms", color, f"Bottom {index}", f"Color {index}", "casual")
            for index, color in enumerate(bottom_colors)
        ]

        response = self.client.post(
            "/recommendations",
            headers=headers,
            json={"occasion": "Casual", "max_results": 6, "piece_counts": [2]},
        )
        self.assertEqual(200, response.status_code, response.text)
        outfits = response.json()["recommendations"]
        keys = [frozenset(entry["item_ids"]) for entry in outfits]
        self.assertGreaterEqual(len(outfits), 3)
        self.assertEqual(len(keys), len(set(keys)))
        core_signatures = {
            frozenset(
                item_id for item_id, category in zip(
                    entry["item_ids"], entry["categories"]
                )
                if category in ("tops", "bottoms", "all-body")
            )
            for entry in outfits
        }
        self.assertEqual(len(outfits), len(core_signatures))
        self.assertTrue(all(entry["style"] == "western" for entry in outfits))
        self.assertTrue(all(entry["piece_count"] == 2 for entry in outfits))
        used_ids = {item_id for entry in outfits for item_id in entry["item_ids"]}
        self.assertEqual(set(tops), used_ids & set(tops))
        self.assertEqual(set(bottoms), used_ids & set(bottoms))

        refreshed = self.client.post(
            "/recommendations",
            headers=headers,
            json={
                "occasion": "Casual",
                "max_results": 6,
                "piece_counts": [2],
                "recently_shown": [
                    {"item_ids": entry["item_ids"], "style": entry["style"]}
                    for entry in outfits
                ],
            },
        )
        self.assertEqual(200, refreshed.status_code, refreshed.text)
        next_outfits = refreshed.json()["recommendations"]
        next_core_signatures = {
            frozenset(
                item_id for item_id, category in zip(
                    entry["item_ids"], entry["categories"]
                )
                if category in ("tops", "bottoms", "all-body")
            )
            for entry in next_outfits
        }
        self.assertTrue(next_outfits)
        self.assertTrue(core_signatures.isdisjoint(next_core_signatures))

    def test_recommendation_pages_return_five_new_unique_outfits(self):
        headers = self._register("Recommendation Pages", "recommendation-pages@example.com")
        tops = [
            self._add(
                headers, "Tops", (180, 45 + index * 8, 70),
                f"Casual top {index}", style="casual",
            )
            for index in range(5)
        ]
        bottoms = [
            self._add(
                headers, "Bottoms", (25 + index * 8, 35, 45),
                f"Casual jeans {index}", style="casual",
            )
            for index in range(5)
        ]

        first_response = self.client.post(
            "/recommendations",
            headers=headers,
            json={"occasion": "Casual", "piece_counts": [2], "max_results": 5},
        )
        self.assertEqual(200, first_response.status_code, first_response.text)
        first_body = first_response.json()
        first = first_body["recommendations"]
        first_keys = {frozenset(entry["item_ids"]) for entry in first}
        self.assertEqual("Casual", first_body["occasion"])
        self.assertLessEqual(len(first), 5)
        self.assertEqual(len(first), len(first_keys))
        self.assertTrue(first_body["has_more"])
        self.assertTrue(all(set(entry["item_ids"]) <= set(tops + bottoms) for entry in first))

        second_response = self.client.post(
            "/recommendations",
            headers=headers,
            json={
                "occasion": "Casual",
                "piece_counts": [2],
                "max_results": 5,
                "recently_shown": [
                    {"item_ids": entry["item_ids"], "style": entry["style"]}
                    for entry in first
                ],
            },
        )
        self.assertEqual(200, second_response.status_code, second_response.text)
        second = second_response.json()["recommendations"]
        second_keys = {frozenset(entry["item_ids"]) for entry in second}
        self.assertTrue(second)
        self.assertLessEqual(len(second), 5)
        self.assertEqual(len(second), len(second_keys))
        self.assertTrue(first_keys.isdisjoint(second_keys))
        self.assertTrue(all(set(entry["item_ids"]) <= set(tops + bottoms) for entry in second))

    def test_removed_suggestion_item_is_saved_and_penalized_per_user_and_occasion(self):
        headers = self._register(
            "Item Preference", "item-preference@example.com"
        )
        tops = [
            self._add(
                headers, "Tops", (75 + index * 30, 95, 125),
                f"Casual top {index}", style="casual",
            )
            for index in range(2)
        ]
        bottoms = [
            self._add(
                headers, "Bottoms", (25 + index * 30, 30, 40),
                f"Casual trousers {index}", style="casual",
            )
            for index in range(2)
        ]
        payload = {
            "occasion": "Casual",
            "piece_counts": [2],
            "max_results": 20,
            "variation_seed": 71,
        }
        before_response = self.client.post(
            "/recommendations", headers=headers, json=payload
        )
        self.assertEqual(200, before_response.status_code, before_response.text)
        before = before_response.json()["recommendations"]
        target = next(entry for entry in before if tops[0] in entry["item_ids"])
        removed_id = tops[0]
        other_occasion_payload = {**payload, "occasion": "Travel"}
        other_occasion_before = self.client.post(
            "/recommendations", headers=headers, json=other_occasion_payload
        ).json()["recommendations"]

        saved = self.client.post(
            "/recommendations/feedback",
            headers=headers,
            json={
                "item_ids": target["item_ids"],
                "action": "remove_item",
                "item_id": removed_id,
                "occasion": "Casual",
            },
        )
        self.assertEqual(200, saved.status_code, saved.text)
        self.assertEqual("remove_item", saved.json()["action"])

        after_response = self.client.post(
            "/recommendations", headers=headers, json=payload
        )
        self.assertEqual(200, after_response.status_code, after_response.text)
        after = after_response.json()["recommendations"]
        self.assertNotIn(
            frozenset(target["item_ids"]),
            {frozenset(entry["item_ids"]) for entry in after},
        )
        self.assertTrue(all(removed_id not in entry["item_ids"] for entry in after))
        other_occasion_after = self.client.post(
            "/recommendations", headers=headers, json=other_occasion_payload
        ).json()["recommendations"]
        other_before_score = next(
            entry["rank_score"] for entry in other_occasion_before
            if set(entry["item_ids"]) == set(target["item_ids"])
        )
        other_after_score = next(
            entry["rank_score"] for entry in other_occasion_after
            if set(entry["item_ids"]) == set(target["item_ids"])
        )
        self.assertEqual(other_before_score, other_after_score)

        with self.TestSession() as db:
            preference = db.query(ItemPreferenceFeedback).filter(
                ItemPreferenceFeedback.ItemId == removed_id,
            ).one()
            self.assertEqual("Casual", preference.Occasion)
            self.assertTrue(preference.Disliked)

        invalid = self.client.post(
            "/recommendations/feedback",
            headers=headers,
            json={
                "item_ids": target["item_ids"],
                "action": "remove_item",
                "item_id": bottoms[1] if bottoms[1] not in target["item_ids"] else 999999,
                "occasion": "Casual",
            },
        )
        self.assertEqual(422, invalid.status_code)

    def test_recommendations_accept_variation_seed_and_complete_available_looks(self):
        headers = self._register(
            "Seeded Suggestions", "seeded-suggestions@example.com"
        )
        tops = [
            self._add(headers, "Tops", (80, 90, 100), f"Basic casual top {index}", style="casual")
            for index in range(3)
        ]
        bottoms = [
            self._add(headers, "Bottoms", (80, 90, 100), f"Casual jeans {index}", style="casual")
            for index in range(3)
        ]
        self._add(headers, "Shoes", (80, 90, 100), "Casual sneakers", style="casual")
        self._add(headers, "Bags", (80, 90, 100), "Everyday bag", style="casual")
        self._add(headers, "Accessories", (80, 90, 100), "Simple accessory", style="casual")

        payload = {
            "occasion": "Casual",
            "max_results": 1,
            "variation_seed": 109,
        }
        first = self.client.post(
            "/recommendations", headers=headers, json=payload
        )
        repeated = self.client.post(
            "/recommendations", headers=headers, json=payload
        )
        changed_seed = self.client.post(
            "/recommendations",
            headers=headers,
            json={**payload, "variation_seed": 110},
        )
        self.assertEqual(200, first.status_code, first.text)
        self.assertEqual(200, repeated.status_code, repeated.text)
        self.assertEqual(200, changed_seed.status_code, changed_seed.text)
        self.assertEqual(
            first.json()["recommendations"],
            repeated.json()["recommendations"],
            "A variation seed should make a request reproducible.",
        )
        self.assertNotEqual(
            first.json()["recommendations"][0]["item_ids"],
            changed_seed.json()["recommendations"][0]["item_ids"],
            "A new seed should explore a different tied combination.",
        )
        recommendation = first.json()["recommendations"][0]
        self.assertTrue(set(tops) & set(recommendation["item_ids"]))
        self.assertTrue(set(bottoms) & set(recommendation["item_ids"]))
        self.assertIn("shoes", recommendation["categories"])
        self.assertTrue(
            {"bags", "accessories", "scarves"} & set(recommendation["categories"])
        )

    def test_recommendation_refresh_explores_an_unseen_style(self):
        headers = self._register("Style Rotation", "style-rotation@example.com")
        for index in range(3):
            self._add(
                headers, "Tops", (200, 30 + index, 40),
                f"Formal top {index}", f"Color {index}", "festive",
            )
            self._add(
                headers, "Bottoms", (25 + index, 30, 45),
                f"Formal bottom {index}", f"Color {index}", "festive",
            )
            self._add(
                headers, "Kurti", (190, 45 + index, 100),
                f"Formal kurti {index}", f"Kurti color {index}", "festive",
            )
            self._add(
                headers, "Shalwar", (240, 235 - index, 220),
                f"Formal shalwar {index}", f"Shalwar color {index}", "festive",
            )
        self._add(
            headers, "Outerwear", (45, 50, 80),
            "Formal jacket", "Navy", "festive",
        )

        first_response = self.client.post(
            "/recommendations",
            headers=headers,
            json={"occasion": "Wedding", "max_results": 1, "piece_counts": [2, 3]},
        )
        self.assertEqual(200, first_response.status_code, first_response.text)
        first = first_response.json()["recommendations"]
        self.assertTrue(first)

        second_response = self.client.post(
            "/recommendations",
            headers=headers,
            json={
                "occasion": "Wedding",
                "max_results": 1,
                "piece_counts": [2, 3],
                "recently_shown": [
                    {"item_ids": entry["item_ids"], "style": entry["style"]}
                    for entry in first
                ],
            },
        )
        self.assertEqual(200, second_response.status_code, second_response.text)
        second = second_response.json()["recommendations"]
        self.assertTrue(second)
        self.assertNotEqual(
            first[0]["style"],
            second[0]["style"],
            "Refresh should prefer another occasion-appropriate style when available.",
        )
        self.assertNotEqual(set(first[0]["item_ids"]), set(second[0]["item_ids"]))

    def test_suggestions_distinguish_casual_from_wedding_and_formal(self):
        headers = self._register("Occasion Match", "occasion-match@example.com")
        casual_tops = [
            self._add(headers, "Tops", (200, 30 + index, 40), f"Casual top {index}",
                      f"Color {index}", "casual")
            for index in range(3)
        ]
        casual_bottoms = [
            self._add(headers, "Bottoms", (25 + index, 30, 45), f"Casual bottom {index}",
                      f"Color {index}", "casual")
            for index in range(3)
        ]
        kurti = self._add(
            headers, "Kurti", (190, 45, 100), "Festive Kurti", "Rose", "festive"
        )
        shalwar = self._add(
            headers, "Shalwar", (240, 235, 220), "Festive Shalwar", "Cream", "festive"
        )
        formal_blouse = self._add(
            headers, "Tops", (240, 235, 220),
            "Plain sophisticated blouse", "Cream", "semi-formal",
        )
        formal_trousers = self._add(
            headers, "Bottoms", (25, 25, 25),
            "Tailored formal trousers", "Black", "semi-formal",
        )
        dupatta = self._add(
            headers, "Dupatta", (205, 165, 65), "Festive Dupatta", "Gold", "festive"
        )

        def recommend(occasion):
            response = self.client.post(
                "/recommendations", headers=headers,
                json={"occasion": occasion, "max_results": 6, "piece_counts": [2, 3]},
            )
            self.assertEqual(200, response.status_code, response.text)
            return response.json()["recommendations"]

        casual = recommend("Casual")
        wedding = recommend("Wedding")
        formal = recommend("Formal")
        party = recommend("Party Wear")

        self.assertTrue(casual)
        self.assertTrue(wedding)
        self.assertTrue(formal)
        self.assertTrue(party)
        self.assertTrue(any(
            set(entry["item_ids"]) & set(casual_tops)
            and set(entry["item_ids"]) & set(casual_bottoms)
            for entry in casual
        ))
        self.assertTrue(any(
            {kurti, shalwar} <= set(entry["item_ids"]) for entry in wedding
        ))
        self.assertTrue(any(dupatta in entry["item_ids"] for entry in wedding))
        wedding_core = next(
            entry for entry in wedding
            if {kurti, shalwar} <= set(entry["item_ids"])
        )
        self.assertTrue(all(
            not (set(entry["item_ids"]) & set(casual_tops))
            and not (set(entry["item_ids"]) & set(casual_bottoms))
            for entry in wedding
        ))
        self.assertNotEqual(
            {frozenset(entry["item_ids"]) for entry in casual},
            {frozenset(entry["item_ids"]) for entry in wedding},
        )
        formal_core = next(
            entry for entry in formal
            if {formal_blouse, formal_trousers} <= set(entry["item_ids"])
        )
        self.assertTrue(all(
            not (set(entry["item_ids"]) & set(casual_tops))
            and not (set(entry["item_ids"]) & set(casual_bottoms))
            for entry in formal
        ))
        party_core = next(
            entry for entry in party
            if {kurti, shalwar} <= set(entry["item_ids"])
        )
        self.assertTrue(all(
            not (set(entry["item_ids"]) & set(casual_tops))
            and not (set(entry["item_ids"]) & set(casual_bottoms))
            for entry in party
        ))

    def test_formal_recommendations_filter_visual_print_and_bridal_metadata(self):
        headers = self._register(
            "Formal Visual Filter",
            f"formal-visual-filter-{os.getpid()}@example.com",
        )
        patterned_id = self._add(
            headers, "Tops", (30, 30, 30), "Blue blouse",
            "Navy", "formal",
        )
        plain_id = self._add(
            headers, "Tops", (35, 35, 35), "Plain sophisticated blouse",
            "Black", "semi-formal",
        )
        trousers_id = self._add(
            headers, "Bottoms", (25, 25, 25), "Tailored formal trousers",
            "Black", "semi-formal",
        )
        bridal_id = self._add(
            headers, "Tops", (40, 40, 40), "Bridal embroidered blouse",
            "Black", "bridal",
        )
        wedding_skirt_id = self._add(
            headers, "Bottoms", (25, 25, 25), "Wedding satin skirt",
            "Black", "festive",
        )
        wedding_blouse_id = self._add(
            headers, "Tops", (35, 35, 35), "Wedding embroidered blouse",
            "Black", "festive",
        )
        embellished_blouse_id = self._add(
            headers, "Tops", (45, 45, 45), "Heavily embellished blouse",
            "Black", "festive",
        )
        wardrobe = [
            WardrobeItem(
                item_id=patterned_id,
                category_name="Tops",
                label="Blue blouse (Tops)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#1E1E1E",
                color_name="Black",
                busy=0.9,
                formality=1,
                style_name="formal",
            ),
            WardrobeItem(
                item_id=plain_id,
                category_name="Tops",
                label="Plain sophisticated blouse (Tops)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#232323",
                color_name="Black",
                busy=0.2,
                formality=1,
                style_name="semi-formal",
            ),
            WardrobeItem(
                item_id=trousers_id,
                category_name="Bottoms",
                label="Tailored formal trousers (Bottoms)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#191919",
                color_name="Black",
                busy=0.2,
                formality=1,
                style_name="semi-formal",
            ),
            WardrobeItem(
                item_id=bridal_id,
                category_name="Tops",
                label="Bridal embroidered blouse (Tops)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#282828",
                color_name="Black",
                busy=0.2,
                formality=2,
                style_name="bridal",
            ),
            WardrobeItem(
                item_id=wedding_skirt_id,
                category_name="Bottoms",
                label="Wedding satin skirt (Bottoms)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#191919",
                color_name="Black",
                model_label="WOMEN-Skirts",
                busy=0.2,
                formality=2,
                style_name="festive",
            ),
            WardrobeItem(
                item_id=wedding_blouse_id,
                category_name="Tops",
                label="Wedding embroidered blouse (Tops)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#232323",
                color_name="Black",
                model_label="WOMEN-Blouses_Shirts",
                busy=0.2,
                formality=2,
                style_name="festive",
            ),
            WardrobeItem(
                item_id=embellished_blouse_id,
                category_name="Tops",
                label="Heavily embellished blouse (Tops)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#2D2D2D",
                color_name="Black",
                model_label="WOMEN-Blouses_Shirts",
                busy=0.9,
                formality=2,
                style_name="festive",
            ),
        ]
        with (
            patch(
                "routers.recommendations._wardrobe_items",
                return_value=(wardrobe, []),
            ),
            patch(
                "inference.predictor.predict",
                return_value={"compatibility_class": 1, "score": 0.9},
            ) as predict_mock,
        ):
            predict_mock.many.side_effect = lambda rows: [
                {"compatibility_class": 1, "score": 0.9} for _ in rows
            ]
            response = self.client.post(
                "/recommendations",
                headers=headers,
                json={"occasion": "Formal", "piece_counts": [2], "max_results": 5},
            )

        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertEqual("Formal", body["occasion"])
        self.assertTrue(body["recommendations"])
        self.assertTrue(any(
            {plain_id, trousers_id} <= set(entry["item_ids"])
            for entry in body["recommendations"]
        ))
        self.assertTrue(all(
            patterned_id not in entry["item_ids"]
            and bridal_id not in entry["item_ids"]
            and wedding_skirt_id not in entry["item_ids"]
            and wedding_blouse_id not in entry["item_ids"]
            and embellished_blouse_id not in entry["item_ids"]
            for entry in body["recommendations"]
        ))

    def test_formal_api_returns_suits_and_modern_semi_formal_looks_together(self):
        headers = self._register(
            "Formal Mixed Looks",
            f"formal-mixed-looks-{os.getpid()}@example.com",
        )

        def wardrobe_item(
            item_id, category, label, model_label=None, style="semi-formal",
            formality=1,
        ):
            return WardrobeItem(
                item_id=item_id,
                category_name=category,
                label=label,
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#8B1E2D",
                model_label=model_label,
                busy=0.1,
                formality=formality,
                style_name=style,
            )

        wardrobe = [
            wardrobe_item(6301, "Suit", "Navy formal suit", "MEN-Suiting"),
            wardrobe_item(6302, "Formal Shirt", "White formal shirt"),
            wardrobe_item(
                6303, "Bottoms", "Plain black skirt", "WOMEN-Skirts",
            ),
            wardrobe_item(
                6304, "Tops", "Elegant blouse", "WOMEN-Blouses_Shirts",
            ),
            wardrobe_item(6305, "Formal Pants", "Tailored formal trousers"),
            wardrobe_item(
                6306, "Suit", "Bridal red suit", "MEN-Suiting",
                style="bridal", formality=3,
            ),
            wardrobe_item(
                6307, "Suit", "Festive embellished suit", "MEN-Suiting",
                style="festive", formality=2,
            ),
        ]
        available_rows = [(
            SimpleNamespace(ItemId=1, IsInLaundry=False, Season=None),
            "Suit",
        )]

        with (
            patch(
                "routers.recommendations._user_items",
                return_value=available_rows,
            ),
            patch(
                "routers.recommendations._available_user_items",
                return_value=available_rows,
            ),
            patch(
                "routers.recommendations.item_is_eligible",
                return_value=True,
            ),
            patch(
                "routers.recommendations._wardrobe_items",
                return_value=(wardrobe, []),
            ),
            patch(
                "inference.predictor.predict",
                return_value={"compatibility_class": 1, "score": 0.9},
            ) as predict_mock,
        ):
            predict_mock.many.side_effect = lambda rows: [
                {"compatibility_class": 1, "score": 0.9} for _ in rows
            ]
            response = self.client.post(
                "/recommendations",
                headers=headers,
                json={"occasion": "Formal", "piece_counts": [2], "max_results": 6},
            )

        self.assertEqual(200, response.status_code, response.text)
        recommendations = response.json()["recommendations"]
        keys = {
            frozenset(entry["item_ids"]) for entry in recommendations
        }
        self.assertIn(frozenset({6301, 6302}), keys)
        self.assertIn(frozenset({6303, 6304}), keys)
        self.assertIn(frozenset({6304, 6305}), keys)
        self.assertTrue(all(
            6306 not in entry["item_ids"] and 6307 not in entry["item_ids"]
            for entry in recommendations
        ))

    def test_formal_api_excludes_traditional_and_includes_skirt_blouse_looks(self):
        headers = self._register(
            "Formal Traditional Filter",
            f"formal-traditional-filter-{os.getpid()}@example.com",
        )
        qameez_id = self._add(
            headers, "Kameez", (130, 40, 70), "Maroon kameez", "Maroon", "formal"
        )
        kurti_id = self._add(
            headers, "Kurti", (80, 50, 100), "Black kurti", "Black", "semi-formal"
        )
        shalwar_kameez_id = self._add(
            headers, "Shalwar Kameez", (45, 50, 60),
            "Formal shalwar kameez", "Charcoal", "formal",
        )
        misclassified_id = self._add(
            headers, "Tops", (220, 210, 195),
            "Elegant blouse", "Cream", "semi-formal",
        )
        blouse_id = self._add(
            headers, "Tops", (235, 230, 215),
            "Plain sophisticated blouse", "Ivory", "semi-formal",
        )
        skirt_id = self._add(
            headers, "Bottoms", (215, 200, 170),
            "Beige silk skirt", "Beige", "semi-formal",
        )
        festive_silk_id = self._add(
            headers, "Bottoms", (35, 35, 40),
            "Black silk skirt", "Black", "festive",
        )
        navy_blouse_id = self._add(
            headers, "Tops", (25, 35, 75),
            "Navy blouse", "Navy", "casual",
        )
        trousers_id = self._add(
            headers, "Bottoms", (35, 35, 40),
            "Tailored formal trousers", "Black", "semi-formal",
        )
        with self.TestSession() as db:
            category = (
                db.query(ClothingCategory)
                .filter(ClothingCategory.CategoryName == "Saree")
                .first()
            )
            if category is None:
                category = ClothingCategory(CategoryName="Saree")
                db.add(category)
                db.commit()
                db.refresh(category)
            self.category_ids["Saree"] = category.CategoryId
        saree_id = self._add(
            headers, "Saree", (170, 35, 70), "Maroon saree", "Maroon", "festive"
        )
        misclassified_saree_id = self._add(
            headers, "Tops", (60, 80, 145), "Blue sari", "Blue", "festive"
        )

        def wardrobe_item(
            item_id, category, label, model_label=None, formality=1, style="formal"
        ):
            return WardrobeItem(
                item_id=item_id,
                category_name=category,
                label=label,
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#282828",
                busy=0.2,
                formality=formality,
                model_label=model_label,
                style_name=style,
            )

        traditional_items = [
            wardrobe_item(qameez_id, "Kameez", "Maroon kameez (Kameez)"),
            wardrobe_item(kurti_id, "Kurti", "Black kurti (Kurti)"),
            wardrobe_item(
                shalwar_kameez_id, "Shalwar Kameez",
                "Formal shalwar kameez (Shalwar Kameez)",
            ),
            wardrobe_item(
                misclassified_id, "Tops", "Elegant blouse (Tops)",
                model_label="women_kurta",
            ),
        ]
        trousers = wardrobe_item(
            trousers_id, "Bottoms", "Tailored formal trousers (Bottoms)"
        )
        blouse = wardrobe_item(
            blouse_id, "Tops", "Plain sophisticated blouse (Tops)"
        )
        skirt = wardrobe_item(
            skirt_id, "Bottoms", "Beige silk skirt (Bottoms)",
            model_label="WOMEN-Skirts", formality=2, style="semi-formal",
        )
        festive_silk_skirt = wardrobe_item(
            festive_silk_id, "Bottoms", "Black silk skirt (Bottoms)",
            model_label="WOMEN-Skirts", formality=2, style="festive",
        )
        navy_blouse = wardrobe_item(
            navy_blouse_id, "Tops", "Navy blouse (Tops)",
            model_label="MEN-Sweatshirts_Hoodies", formality=0, style="casual",
        )
        saree = wardrobe_item(
            saree_id, "Saree", "Maroon saree (Saree)",
            model_label="saree", formality=2, style="festive",
        )
        misclassified_saree = wardrobe_item(
            misclassified_saree_id, "Tops", "Blue sari (Tops)",
            model_label="saree", formality=2, style="festive",
        )

        with (
            patch(
                "routers.recommendations._wardrobe_items",
                return_value=(
                    [
                        *traditional_items, trousers, blouse, skirt, navy_blouse,
                        festive_silk_skirt, saree, misclassified_saree,
                    ],
                    [],
                ),
            ),
            patch(
                "inference.predictor.predict",
                return_value={"compatibility_class": 1, "score": 0.9},
            ) as predict_mock,
        ):
            predict_mock.many.side_effect = lambda rows: [
                {"compatibility_class": 1, "score": 0.9} for _ in rows
            ]
            response = self.client.post(
                "/recommendations",
                headers=headers,
                json={"occasion": "Formal", "piece_counts": [2], "max_results": 5},
            )

        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertEqual("Formal", body["occasion"])
        self.assertTrue(body["recommendations"])
        self.assertTrue(any(
            {blouse_id, trousers_id} <= set(entry["item_ids"])
            for entry in body["recommendations"]
        ))
        self.assertTrue(any(
            {skirt_id, navy_blouse_id} <= set(entry["item_ids"])
            for entry in body["recommendations"]
        ))
        traditional_ids = {
            qameez_id, kurti_id, shalwar_kameez_id, misclassified_id,
        }
        self.assertTrue(all(
            traditional_ids.isdisjoint(entry["item_ids"])
            for entry in body["recommendations"]
        ))
        self.assertTrue(all(
            saree_id not in entry["item_ids"]
            and misclassified_saree_id not in entry["item_ids"]
            and festive_silk_id not in entry["item_ids"]
            for entry in body["recommendations"]
        ))

        with (
            patch(
                "routers.recommendations._wardrobe_items",
                return_value=([traditional_items[0], trousers], []),
            ),
            patch(
                "inference.predictor.predict",
                return_value={"compatibility_class": 1, "score": 0.9},
            ),
        ):
            empty_response = self.client.post(
                "/recommendations",
                headers=headers,
                json={"occasion": "Formal", "piece_counts": [2], "max_results": 5},
            )

        self.assertEqual(200, empty_response.status_code, empty_response.text)
        empty_body = empty_response.json()
        self.assertEqual([], empty_body["recommendations"])
        self.assertEqual(
            "No suitable formal combinations are available in your wardrobe.",
            empty_body["message"],
        )

    def test_wedding_suggestions_surface_each_dress_and_lehenga(self):
        headers = self._register("Wedding Coverage", "wedding-coverage@example.com")
        dresses = [
            self._add(
                headers, "Dresses", (145 + index * 12, 35, 65),
                f"Festive dress {index}", f"Color {index}", "festive",
            )
            for index in range(5)
        ]
        lehengas = [
            self._add(
                headers, "Lehenga", (125 + index * 10, 70, 85),
                f"Festive lehenga {index}", f"Color {index}", "festive",
            )
            for index in range(4)
        ]
        self._add(
            headers, "Tops", (240, 235, 220), "Formal blouse", "Cream", "formal"
        )
        self._add(
            headers, "Dupatta", (40, 40, 45), "Black dupatta", "Black", "formal"
        )
        self._add(
            headers, "Shoes", (25, 25, 25), "Formal black shoes", "Black", "formal"
        )
        self._add(
            headers, "Bags", (65, 55, 50), "Formal clutch", "Brown", "formal"
        )

        response = self.client.post(
            "/recommendations",
            headers=headers,
            json={"occasion": "Wedding", "max_results": 20},
        )
        self.assertEqual(200, response.status_code, response.text)
        recommendations = response.json()["recommendations"]
        shown_ids = {
            item_id for entry in recommendations for item_id in entry["item_ids"]
        }

        self.assertTrue(set(dresses) <= shown_ids)
        self.assertTrue(set(lehengas) <= shown_ids)
        self.assertTrue(all("shoes" in entry["categories"] for entry in recommendations))
        self.assertTrue(any("scarves" in entry["categories"] for entry in recommendations))
        self.assertTrue(any("bags" in entry["categories"] for entry in recommendations))

    def test_wedding_recommendations_include_owned_saree_without_separate_blouse(self):
        headers = self._register(
            "Wedding Saree", f"wedding-saree-{os.getpid()}@example.com"
        )
        with self.TestSession() as db:
            category = (
                db.query(ClothingCategory)
                .filter(ClothingCategory.CategoryName == "Saree")
                .first()
            )
            if category is None:
                category = ClothingCategory(CategoryName="Saree")
                db.add(category)
                db.commit()
                db.refresh(category)
            self.category_ids["Saree"] = category.CategoryId

        saree_id = self._add(
            headers, "Saree", (170, 35, 70), "Red wedding sari", "Red", "festive"
        )
        shoes_id = self._add(
            headers, "Shoes", (45, 40, 35), "Formal wedding shoes", "Brown", "formal"
        )
        response = self.client.post(
            "/recommendations",
            headers=headers,
            json={
                "occasion": "Wedding",
                "piece_counts": [2],
                "max_results": 5,
            },
        )

        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertNotIn(saree_id, body["skipped_item_ids"])
        self.assertGreater(body["candidates_checked"], 0, body)
        recommendations = body["recommendations"]
        self.assertTrue(recommendations)
        self.assertTrue(any(
            saree_id in entry["item_ids"] for entry in recommendations[:5]
        ))
        self.assertTrue(all(
            set(entry["item_ids"]) <= {saree_id, shoes_id}
            for entry in recommendations
        ))

    def test_funeral_aliases_and_feedback_stay_occasion_scoped(self):
        headers = self._register("Funeral Occasion", "funeral-occasion@example.com")
        formal_tops = [
            self._add(
                headers, "Tops", color, name, color_name, "formal",
            )
            for color, name, color_name in (
                ((245, 243, 235), "White formal kameez", "White"),
                ((20, 20, 20), "Black formal kameez", "Black"),
            )
        ]
        formal_bottoms = [
            self._add(
                headers, "Bottoms", color, name, color_name, "formal",
            )
            for color, name, color_name in (
                ((20, 20, 20), "Black formal trousers", "Black"),
                ((240, 235, 220), "Cream formal trousers", "Cream"),
            )
        ]
        bright_top = self._add(
            headers, "Tops", (255, 15, 20), "Bright red partywear top",
            "Bright Red", "festive",
        )
        bridal_bottom = self._add(
            headers, "Bottoms", (255, 210, 0), "Gold glitter bridal skirt",
            "Gold", "festive",
        )
        shoes = self._add(
            headers, "Shoes", (25, 25, 25), "Understated black flats",
            "Black", "formal",
        )
        bag = self._add(
            headers, "Bags", (25, 25, 25), "Plain black bag",
            "Black", "formal",
        )
        jewelry = self._add(
            headers, "Accessories", (25, 25, 25), "Simple black accessory",
            "Black", "formal",
        )
        dupatta = self._add(
            headers, "Dupatta", (25, 25, 25), "Plain black dupatta",
            "Black", "formal",
        )
        festive_lehenga = self._add(
            headers, "Lehenga", (70, 65, 75),
            "Muted grey festive lehenga", "Grey", "festive",
        )
        wedding_gown = self._add(
            headers, "Dresses", (35, 35, 40),
            "Black embroidered wedding gown", "Black", "festive",
        )

        response = self.client.post(
            "/recommendations",
            headers=headers,
            json={"occasion": "janaza", "max_results": 20},
        )
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("Funeral", response.json()["occasion"])
        funeral_recommendations = response.json()["recommendations"]
        self.assertTrue(funeral_recommendations)
        self.assertTrue(all(
            not ({bright_top, bridal_bottom} & set(entry["item_ids"]))
            for entry in funeral_recommendations
        ))
        self.assertTrue(all(
            not ({festive_lehenga, wedding_gown} & set(entry["item_ids"]))
            for entry in funeral_recommendations
        ))
        self.assertTrue(all(
            not ({shoes, bag, jewelry, dupatta} & set(entry["item_ids"]))
            for entry in funeral_recommendations
        ))

        target = funeral_recommendations[0]["item_ids"]
        feedback = self.client.post(
            "/recommendations/feedback",
            headers=headers,
            json={
                "item_ids": target,
                "action": "not_for_occasion",
                "occasion": "memorial",
            },
        )
        self.assertEqual(200, feedback.status_code, feedback.text)

        funeral_after_feedback = self.client.post(
            "/recommendations",
            headers=headers,
            json={"occasion": "condolence", "max_results": 20},
        )
        self.assertEqual(200, funeral_after_feedback.status_code)
        self.assertEqual("Funeral", funeral_after_feedback.json()["occasion"])
        self.assertNotIn(
            set(target),
            [set(entry["item_ids"]) for entry in
             funeral_after_feedback.json()["recommendations"]],
        )

        general = self.client.post(
            "/recommendations",
            headers=headers,
            json={"max_results": 20, "piece_counts": [2]},
        )
        self.assertEqual(200, general.status_code, general.text)
        self.assertIn(
            set(target),
            [set(entry["item_ids"]) for entry in general.json()["recommendations"]],
            "Funeral-specific feedback must not become a general dislike.",
        )

        generated = self.client.post(
            "/outfits/generate",
            headers=headers,
            json={
                "selected_item_ids": [formal_tops[0], formal_bottoms[0]],
                "occasion": "janaza",
                "max_results": 3,
            },
        )
        self.assertEqual(200, generated.status_code, generated.text)
        self.assertEqual("Funeral", generated.json()["occasion"])
        self.assertTrue(generated.json()["outfits"])

    def test_funeral_api_final_guard_excludes_glasses_misclassified_as_tops(self):
        headers = self._register(
            "Funeral Misclassified Glasses",
            f"funeral-misclassified-glasses-{os.getpid()}@example.com",
        )
        glasses_id = self._add(
            headers, "Tops", (15, 15, 15), "Black reading glasses",
            "Black", "formal",
        )
        top_id = self._add(
            headers, "Tops", (30, 30, 30), "Plain black formal kameez",
            "Black", "formal",
        )
        bottom_id = self._add(
            headers, "Bottoms", (25, 25, 25), "Plain black trousers",
            "Black", "formal",
        )
        wardrobe = [
            WardrobeItem(
                item_id=item_id,
                category_name=category,
                label=label,
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#101010",
                color_name="Black",
                style_name="formal",
            )
            for item_id, category, label in (
                (glasses_id, "Tops", "Black reading glasses (Tops)"),
                (top_id, "Tops", "Plain black formal kameez (Tops)"),
                (bottom_id, "Bottoms", "Plain black trousers (Bottoms)"),
            )
        ]
        generated = {
            "recommendations": [
                {
                    "item_ids": [glasses_id, bottom_id],
                    "labels": ["Black reading glasses", "Plain black trousers"],
                    "categories": ["tops", "bottoms"],
                    "piece_count": 2,
                    "model_class": 1,
                    "model_probability": 0.9,
                    "rank_score": 0.9,
                    "reasons": [],
                },
                {
                    "item_ids": [top_id, bottom_id],
                    "labels": ["Plain black formal kameez", "Plain black trousers"],
                    "categories": ["tops", "bottoms"],
                    "piece_count": 2,
                    "model_class": 1,
                    "model_probability": 0.8,
                    "rank_score": 0.8,
                    "reasons": [],
                },
            ],
            "message": "Suggestions ready.",
            "candidates_checked": 2,
            "has_more": False,
        }

        with (
            patch(
                "routers.recommendations._wardrobe_items",
                return_value=(wardrobe, []),
            ),
            patch(
                "inference.recommendation.recommend_outfits",
                return_value=generated,
            ),
        ):
            response = self.client.post(
                "/recommendations",
                headers=headers,
                json={"occasion": "Funeral", "piece_counts": [2], "max_results": 5},
            )

        self.assertEqual(200, response.status_code, response.text)
        recommendations = response.json()["recommendations"]
        self.assertTrue(recommendations)
        self.assertTrue(all(
            glasses_id not in entry["item_ids"] for entry in recommendations
        ))
        self.assertEqual([[top_id, bottom_id]], [
            entry["item_ids"] for entry in recommendations
        ])

    def test_funeral_api_paginates_clothing_without_any_accessories(self):
        headers = self._register(
            "Funeral Clothing Only",
            f"funeral-clothing-only-{os.getpid()}@example.com",
        )
        tops = [
            self._add(
                headers, "Tops", (20 + index, 20 + index, 20 + index),
                f"Plain black formal kameez {index}", "Black", "formal",
            )
            for index in range(3)
        ]
        bottoms = [
            self._add(
                headers, "Bottoms", (25 + index, 25 + index, 25 + index),
                f"Plain black formal trousers {index}", "Black", "formal",
            )
            for index in range(3)
        ]
        allowed_ids = set(tops + bottoms)
        request = {
            "occasion": "Funeral",
            "piece_counts": [2],
            "max_results": 2,
        }

        first_response = self.client.post(
            "/recommendations", headers=headers, json=request
        )
        self.assertEqual(200, first_response.status_code, first_response.text)
        first_body = first_response.json()
        first = first_body["recommendations"]
        self.assertTrue(first)
        self.assertLessEqual(len(first), 2)
        self.assertTrue(first_body["has_more"])
        self.assertTrue(all(
            len(entry["item_ids"]) == 2
            and set(entry["item_ids"]) <= allowed_ids
            for entry in first
        ))

        second_response = self.client.post(
            "/recommendations",
            headers=headers,
            json={
                **request,
                "recently_shown": [
                    {"item_ids": entry["item_ids"], "style": entry["style"]}
                    for entry in first
                ],
            },
        )
        self.assertEqual(200, second_response.status_code, second_response.text)
        second = second_response.json()["recommendations"]
        self.assertTrue(second)
        self.assertTrue(all(
            len(entry["item_ids"]) == 2
            and set(entry["item_ids"]) <= allowed_ids
            for entry in second
        ))
        self.assertTrue(
            {frozenset(entry["item_ids"]) for entry in first}.isdisjoint(
                frozenset(entry["item_ids"]) for entry in second
            )
        )

    def test_funeral_api_accepts_simple_clothes_with_casual_collection_tags(self):
        headers = self._register(
            "Funeral Casual Collection Tags",
            f"funeral-casual-tags-{os.getpid()}@example.com",
        )
        top_id = self._add(
            headers, "Tops", (110, 110, 110), "Grey kameez", "Grey", "casual"
        )
        bottom_id = self._add(
            headers, "Bottoms", (25, 25, 25), "Black trousers", "Black",
            "semi-formal",
        )
        bag_id = self._add(
            headers, "Bags", (20, 20, 20), "Black handbag", "Black", "casual"
        )
        western_top_id = top_id + 1000
        printed_kurti_id = top_id + 1001
        skirt_id = bottom_id + 1000
        wardrobe = [
            WardrobeItem(
                item_id=top_id,
                category_name="Tops",
                label="Grey kameez (Tops)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#777777",
                color_name="Grey",
                model_label="women_kurta",
                busy=0.0,
                formality=0,
                style_name="casual",
            ),
            WardrobeItem(
                item_id=bottom_id,
                category_name="Bottoms",
                label="Black trousers (Bottoms)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#191919",
                color_name="Black",
                model_label="WOMEN-Pants",
                busy=0.0,
                formality=1,
                style_name="semi-formal",
            ),
            WardrobeItem(
                item_id=bag_id,
                category_name="Bags",
                label="Black handbag (Bags)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#141414",
                color_name="Black",
                busy=0.0,
                formality=0,
                style_name="casual",
            ),
            WardrobeItem(
                item_id=western_top_id,
                category_name="Tops",
                label="Grey blouse (Tops)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#777777",
                color_name="Grey",
                model_label="WOMEN-Blouses_Shirts",
                busy=0.0,
                formality=0,
                style_name="casual",
            ),
            WardrobeItem(
                item_id=printed_kurti_id,
                category_name="Tops",
                label="Brown kurti (Tops)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#5E4638",
                color_name="Brown",
                model_label="women_kurta",
                busy=0.445,
                formality=0,
                style_name="casual",
            ),
            WardrobeItem(
                item_id=skirt_id,
                category_name="Bottoms",
                label="Off-white skirt (Bottoms)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#E8E4DA",
                color_name="Off-white",
                model_label="WOMEN-Skirts",
                busy=0.672,
                formality=0,
                style_name="casual",
            ),
        ]

        with (
            patch(
                "routers.recommendations._wardrobe_items",
                return_value=(wardrobe, []),
            ),
            patch(
                "inference.predictor.predict",
                return_value={"compatibility_class": 1, "score": 0.9},
            ) as predict_mock,
        ):
            predict_mock.many.side_effect = lambda rows: [
                {"compatibility_class": 1, "score": 0.9} for _ in rows
            ]
            response = self.client.post(
                "/recommendations",
                headers=headers,
                json={"occasion": "Funeral", "piece_counts": [2], "max_results": 5},
            )

        self.assertEqual(200, response.status_code, response.text)
        recommendations = response.json()["recommendations"]
        self.assertTrue(recommendations)
        self.assertTrue(any(
            {top_id, bottom_id} <= set(entry["item_ids"])
            for entry in recommendations
        ))
        self.assertTrue(all(
            bag_id not in entry["item_ids"]
            and not {western_top_id, printed_kurti_id, skirt_id}.intersection(
                entry["item_ids"]
            )
            and set(entry["item_ids"]) <= {
                top_id, bottom_id, western_top_id, printed_kurti_id, skirt_id,
            }
            for entry in recommendations
        ))

    def test_funeral_api_returns_one_piece_without_accessories(self):
        headers = self._register(
            "Funeral One Piece",
            f"funeral-one-piece-{os.getpid()}@example.com",
        )
        dress_id = self._add(
            headers, "Dresses", (25, 25, 25), "Plain black modest abaya",
            "Black", "formal",
        )
        bag_id = self._add(
            headers, "Bags", (30, 30, 30), "Black handbag", "Black", "formal"
        )
        wardrobe = [
            WardrobeItem(
                item_id=dress_id,
                category_name="Dresses",
                label="Plain black modest abaya (Dresses)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#191919",
                color_name="Black",
                model_label="WOMEN-Dresses",
                busy=0.0,
                formality=1,
                style_name="formal",
            ),
            WardrobeItem(
                item_id=bag_id,
                category_name="Bags",
                label="Black handbag (Bags)",
                embedding=np.ones(512, dtype=np.float32),
                color_hex="#1E1E1E",
                color_name="Black",
                formality=1,
                style_name="formal",
            ),
        ]

        with (
            patch(
                "routers.recommendations._wardrobe_items",
                return_value=(wardrobe, []),
            ),
            patch("inference.predictor.predict") as predict_mock,
        ):
            def reject_pairwise_model_for_single_piece(rows):
                if rows:
                    raise AssertionError(
                        "A one-piece Funeral outfit must not call the pairwise model."
                    )
                return []

            predict_mock.many.side_effect = reject_pairwise_model_for_single_piece
            response = self.client.post(
                "/recommendations",
                headers=headers,
                json={"occasion": "Funeral", "piece_counts": [2], "max_results": 5},
            )

            self.assertEqual(200, response.status_code, response.text)
            recommendations = response.json()["recommendations"]
            self.assertEqual([[dress_id]], [
                entry["item_ids"] for entry in recommendations
            ])
            self.assertNotIn(
                bag_id,
                [item_id for entry in recommendations for item_id in entry["item_ids"]],
            )
            feedback = self.client.post(
                "/recommendations/feedback",
                headers=headers,
                json={
                    "item_ids": [dress_id],
                    "action": "like",
                    "occasion": "Funeral",
                },
            )
            self.assertEqual(200, feedback.status_code, feedback.text)
            next_page = self.client.post(
                "/recommendations",
                headers=headers,
                json={
                    "occasion": "Funeral",
                    "piece_counts": [2],
                    "max_results": 5,
                    "recently_shown": [
                        {"item_ids": [dress_id], "style": recommendations[0]["style"]}
                    ],
                },
            )
            self.assertEqual(200, next_page.status_code, next_page.text)
            self.assertEqual([], next_page.json()["recommendations"])

    def test_feedback_persists_progressively_and_is_user_scoped(self):
        alice = self._register("Taste Alice", "taste-alice@example.com")
        bob = self._register("Taste Bob", "taste-bob@example.com")
        alice_top1 = self._add(alice, "Tops", (200, 30, 40), "Red Top", "Red", "casual")
        alice_top2 = self._add(alice, "Tops", (200, 30, 40), "Red Blouse", "Red", "casual")
        alice_bottom1 = self._add(alice, "Bottoms", (25, 30, 45), "Black Trousers", "Black", "casual")
        alice_bottom2 = self._add(alice, "Bottoms", (245, 245, 240), "White Trousers", "White", "casual")
        bob_top = self._add(bob, "Tops", (35, 70, 180), "Blue Top", "Blue", "casual")
        bob_bottom1 = self._add(bob, "Bottoms", (25, 30, 45), "Black Trousers", "Black", "casual")
        self._add(bob, "Bottoms", (245, 245, 240), "White Trousers", "White", "casual")

        def recommendations(headers):
            response = self.client.post(
                "/recommendations", headers=headers,
                json={"max_results": 20, "piece_counts": [2]},
            )
            self.assertEqual(200, response.status_code, response.text)
            return response.json()["recommendations"]

        bob_before = recommendations(bob)
        alice_before = recommendations(alice)
        self.assertGreaterEqual(len(alice_before), 2)
        first_entry = alice_before[0]
        first_ids = first_entry["item_ids"]
        self.assertEqual(200, self.client.post(
            "/recommendations/feedback", headers=alice,
            json={
                "item_ids": first_ids,
                "action": "like",
                "template": first_entry["template"],
                "style": first_entry["style"],
            },
        ).status_code)
        alice_once = recommendations(alice)
        once_score = next(
            entry["rank_score"] for entry in alice_once
            if set(entry["item_ids"]) == set(first_ids)
        )
        base_score = next(
            entry["rank_score"] for entry in alice_before
            if set(entry["item_ids"]) == set(first_ids)
        )
        self.assertGreater(once_score, base_score)

        second_entry = next(
            entry for entry in alice_once
            if set(entry["item_ids"]) != set(first_ids)
        )
        second_ids = second_entry["item_ids"]
        self.assertEqual(200, self.client.post(
            "/recommendations/feedback", headers=alice,
            json={
                "item_ids": second_ids,
                "action": "like",
                "template": second_entry["template"],
                "style": second_entry["style"],
            },
        ).status_code)
        alice_twice = recommendations(alice)
        twice_score = next(
            entry["rank_score"] for entry in alice_twice
            if set(entry["item_ids"]) == set(first_ids)
        )
        self.assertGreater(twice_score, once_score)

        with self.TestSession() as db:
            from models.feedback import OutfitFeedback

            stored = db.query(OutfitFeedback).filter(
                OutfitFeedback.ItemKey == ",".join(map(str, sorted(first_ids))),
            ).one()
            self.assertTrue(stored.Liked)
            self.assertEqual(first_entry["template"], stored.Template)
            self.assertEqual(first_entry["style"], stored.Style)

        self.assertEqual(
            bob_before,
            recommendations(bob),
            "Another user's preference history must not alter this ranking.",
        )

    def test_photo_only_upload_fills_in_details(self):
        headers = self._register("Dina Test", "dina@example.com")
        response = self.client.post(
            "/clothing/auto", headers=headers,
            files={"image": ("kurta.png", _png((200, 30, 60)), "image/png")},
        )
        self.assertEqual(201, response.status_code, response.text)
        body = response.json()
        item, detection = body["item"], body["detection"]
        self.assertTrue(item["ItemName"])
        self.assertTrue(item["Color"])
        self.assertIn(item["Style"], ("casual", "semi-formal", "festive", "bridal"))
        self.assertTrue(item["CategoryName"])
        self.assertTrue(detection["model_label"])
        self.assertGreaterEqual(len(detection["alternatives"]), 1)
        self.assertEqual(item["CategoryName"], detection["alternatives"][0]["category_name"])

        # The user can correct the category in one call.
        other = detection["alternatives"][-1]["category_id"]
        response = self.client.put(
            f"/clothing/{item['ItemId']}", headers=headers, data={"category_id": str(other)}
        )
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(other, response.json()["CategoryId"])

        # Other users can't see it.
        self.assertEqual(404, self.client.get(f"/clothing/{item['ItemId']}", headers=self.bob).status_code)

        bad = self.client.post(
            "/clothing/auto", headers=headers,
            files={"image": ("x.png", b"not an image", "image/png")},
        )
        self.assertGreaterEqual(bad.status_code, 400)

    def test_styled_look_is_composed_cached_and_private(self):
        import routers.composed_looks as looks

        top = self._add(self.alice, "Tops", (30, 60, 200))
        jeans = self._add(self.alice, "Bottoms", (20, 20, 20))
        shoes = self._add(self.alice, "Shoes", (40, 150, 70))
        bag = self._add(self.alice, "Bags", (175, 115, 45))
        accessory = self._add(self.alice, "Accessories", (145, 55, 155))
        coat = self._add(self.alice, "Outerwear", (205, 115, 35))
        scarf = self._add(self.alice, "Dupatta", (130, 55, 155))
        with patch.object(looks, "UPLOAD_DIRECTORY", Path(self.tmp.name)), patch.object(
            looks, "CUTOUT_DIRECTORY", Path(self.tmp.name) / "cutouts"
        ), patch.object(looks, "LOOK_DIRECTORY", Path(self.tmp.name) / "looks"), patch(
            "inference.garment_extraction.extract_garment",
            return_value=_transparent_garment(),
        ):
            first = self.client.post(
                "/outfits/styled-look",
                headers=self.alice,
                json={"item_ids": [top, jeans, coat, scarf, shoes, bag, accessory]},
            )
            self.assertEqual(200, first.status_code, first.text)
            self.assertFalse(first.json()["cached"])
            again = self.client.post(
                "/outfits/styled-look",
                headers=self.alice,
                json={"item_ids": [accessory, bag, shoes, scarf, coat, jeans, top]},
            )
            self.assertTrue(again.json()["cached"])
            open_look = self.client.post(
                "/outfits/styled-look",
                headers=self.alice,
                json={
                    "item_ids": [top, jeans, coat, scarf, shoes, bag, accessory],
                    "variation": "open",
                },
            )
            self.assertEqual(200, open_look.status_code, open_look.text)
            self.assertFalse(open_look.json()["cached"])
            self.assertNotEqual(first.json()["image_url"], open_look.json()["image_url"])
            url = first.json()["image_url"]
            path = url[url.index("/outfits/"):]
            image = self.client.get(path, headers=self.alice)
            self.assertEqual(200, image.status_code)
            self.assertEqual("image/jpeg", image.headers["content-type"])
            self.assertEqual(404, self.client.get(path, headers=self.bob).status_code)
            stolen = self.client.post(
                "/outfits/styled-look", headers=self.bob, json={"item_ids": [top]}
            )
            self.assertEqual(422, stolen.status_code)

    def test_selection_feedback_suppresses_disliked_and_boosts_liked_generated_looks(self):
        headers = self._register("Generator Taste", "generator-taste@example.com")
        top = self._add(headers, "Tops", (30, 60, 200), "Blue Shirt", "Blue", "casual")
        bottom1 = self._add(headers, "Bottoms", (20, 20, 20), "Black Trousers", "Black", "casual")
        bottom2 = self._add(headers, "Bottoms", (245, 245, 240), "White Trousers", "White", "casual")
        shoes = self._add(headers, "Shoes", (245, 245, 240), "White Sneakers", "White", "casual")
        bag = self._add(headers, "Bags", (175, 115, 45), "Tan Tote", "Brown", "casual")

        def generate():
            response = self.client.post(
                "/outfits/generate",
                headers=headers,
                json={"selected_item_ids": [top, bottom1], "max_results": 20},
            )
            self.assertEqual(200, response.status_code, response.text)
            return response.json()["outfits"]

        before = generate()
        self.assertTrue(any(shoes in outfit["item_ids"] for outfit in before))
        self.assertTrue(any(bag in outfit["item_ids"] for outfit in before))
        disliked = before[0]
        feedback = self.client.post(
            "/recommendations/feedback",
            headers=headers,
            json={
                "item_ids": disliked["item_ids"],
                "action": "dislike",
                "template": disliked["template"],
                "style": disliked["style"],
            },
        )
        self.assertEqual(200, feedback.status_code, feedback.text)
        after_dislike = generate()
        self.assertNotIn(
            set(disliked["item_ids"]),
            [set(outfit["item_ids"]) for outfit in after_dislike],
        )

        liked = after_dislike[0]
        base_score = liked["rank_score"]
        response = self.client.post(
            "/recommendations/feedback",
            headers=headers,
            json={
                "item_ids": liked["item_ids"],
                "action": "like",
                "template": liked["template"],
                "style": liked["style"],
            },
        )
        self.assertEqual(200, response.status_code, response.text)
        after_like = generate()
        liked_again = next(
            outfit for outfit in after_like
            if set(outfit["item_ids"]) == set(liked["item_ids"])
        )
        self.assertGreater(liked_again["rank_score"], base_score)

    def test_styled_look_does_not_treat_original_photos_as_cutouts(self):
        import routers.composed_looks as looks

        top = self._add(self.alice, "Tops", (30, 60, 200))
        with patch.object(looks, "UPLOAD_DIRECTORY", Path(self.tmp.name)), patch.object(
            looks, "CUTOUT_DIRECTORY", Path(self.tmp.name) / "cutouts"
        ), patch(
            "inference.garment_extraction.extract_garment",
            side_effect=RuntimeError("garment extraction unavailable"),
        ), patch("routers.clothing._make_cutout", return_value=None):
            response = self.client.post(
                "/outfits/styled-look", headers=self.alice, json={"item_ids": [top]}
            )

        self.assertEqual(503, response.status_code)
        self.assertIn("cut-out is unavailable", response.json()["detail"])

    def test_detect_endpoint_suggests_category(self):
        before_ids = {
            item["ItemId"]
            for item in self.client.get("/clothing", headers=self.alice).json()
        }
        analysis = {
            "alternatives": [("Tops", 0.9)],
            "color_hex": "#FF0000",
            "color_name": "red",
            "item_name": "Red top",
            "formality": "casual",
            "needs_review": False,
        }
        with patch("inference.garment_analysis.analyse_photo", return_value=analysis):
            response = self.client.post(
                "/clothing/detect", headers=self.alice,
                files={"image": ("x.png", _png((255, 0, 0)), "image/png")},
            )
        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertGreaterEqual(len(body["suggestions"]), 1)
        self.assertTrue(body["item_name"])
        self.assertTrue(body["color_hex"].startswith("#"))
        after_ids = {
            item["ItemId"]
            for item in self.client.get("/clothing", headers=self.alice).json()
        }
        self.assertEqual(before_ids, after_ids)
        response = self.client.post(
            "/clothing/detect", headers=self.alice,
            files={"image": ("x.png", b"not an image", "image/png")},
        )
        self.assertEqual(422, response.status_code)

    # --- selection-based complete outfit generation & AI editing ----------
    def test_generate_outfits_from_selection_and_privacy(self):
        headers = self._register("Elena Test", "elena@example.com")
        kameez = self._add(headers, "Kameez", (20, 20, 20), "Black Kameez", "Black", "semi-formal")
        shirt1 = self._add(headers, "Tops", (25, 25, 25), "Black Shirt", "Black", "casual")
        shirt2 = self._add(headers, "Tops", (245, 245, 240), "White Shirt", "White", "casual")
        beige_trousers = self._add(headers, "Bottoms", (215, 195, 160), "Beige Trousers", "Beige", "semi-formal")
        white_trousers = self._add(headers, "Bottoms", (245, 245, 240), "White Trousers", "White", "semi-formal")
        jeans = self._add(headers, "Bottoms", (35, 65, 130), "Blue Jeans", "Blue", "casual")
        skirt = self._add(headers, "Bottoms", (210, 185, 155), "Beige Skirt", "Beige", "semi-formal")
        handbag = self._add(headers, "Bags", (30, 30, 30), "Black Handbag", "Black", "semi-formal")
        shoes = self._add(headers, "Shoes", (235, 235, 230), "White Sneakers", "White", "casual")
        owned = {kameez, shirt1, shirt2, beige_trousers, white_trousers, jeans, skirt, handbag, shoes}

        # Unauthenticated request must fail
        self.assertIn(
            self.client.post("/outfits/generate", json={"selected_item_ids": [kameez]}).status_code,
            (401, 403),
        )
        # Another user cannot generate outfits with Elena's items
        self.assertEqual(
            422,
            self.client.post(
                "/outfits/generate",
                headers=self.bob,
                json={"selected_item_ids": [kameez]},
            ).status_code,
        )

        # 1. Single item selected -> multiple complete outfits retaining kameez
        one = self.client.post(
            "/outfits/generate",
            headers=headers,
            json={"selected_item_ids": [kameez], "max_results": 5},
        )
        self.assertEqual(200, one.status_code, one.text)
        one_body = one.json()
        self.assertGreaterEqual(len(one_body["outfits"]), 3)
        for outfit in one_body["outfits"]:
            self.assertIn(kameez, outfit["item_ids"])
            self.assertGreaterEqual(outfit["piece_count"], 2)
            self.assertTrue(set(outfit["item_ids"]) <= owned)
            self.assertEqual(len(outfit["item_ids"]), len(outfit["items"]))

        # 2. Two shirts + one jeans + one handbag -> two complete outfit alternatives
        two = self.client.post(
            "/outfits/generate",
            headers=headers,
            json={"selected_item_ids": [shirt1, shirt2, jeans, handbag], "max_results": 6},
        )
        self.assertEqual(200, two.status_code, two.text)
        two_outfits = two.json()["outfits"]
        self.assertEqual(2, len(two_outfits))
        for outfit in two_outfits:
            ids = set(outfit["item_ids"])
            self.assertFalse({shirt1, shirt2} <= ids)
            self.assertIn(jeans, ids)
            self.assertIn(handbag, ids)

        # 3. Two shirts + jeans + skirt + handbag -> 4 valid combinations
        four = self.client.post(
            "/outfits/generate",
            headers=headers,
            json={"selected_item_ids": [shirt1, shirt2, jeans, skirt, handbag], "max_results": 8},
        )
        self.assertEqual(200, four.status_code, four.text)
        four_outfits = four.json()["outfits"]
        self.assertEqual(4, len(four_outfits))
        pairs = {
            (shirt1 if shirt1 in o["item_ids"] else shirt2, jeans if jeans in o["item_ids"] else skirt)
            for o in four_outfits
        }
        self.assertEqual({(shirt1, jeans), (shirt1, skirt), (shirt2, jeans), (shirt2, skirt)}, pairs)

        # 4. Complete fixed outfit (shirt + muffler + pants + cap + bag + shoes) -> EXACTLY ONE outfit
        muffler = self._add(headers, "Dupatta", (120, 120, 120), "Grey Muffler", "Grey", "casual")
        cap = self._add(headers, "Accessories", (30, 30, 30), "Black Cap", "Black", "casual")
        self._add(headers, "Outerwear", (40, 60, 110), "Denim Jacket", "Blue", "casual")
        complete_ids = [shirt1, muffler, beige_trousers, cap, handbag, shoes]
        fixed = self.client.post(
            "/outfits/generate",
            headers=headers,
            json={"selected_item_ids": complete_ids, "max_results": 8},
        )
        self.assertEqual(200, fixed.status_code, fixed.text)
        fixed_body = fixed.json()
        self.assertEqual(1, len(fixed_body["outfits"]))
        self.assertEqual(set(complete_ids), set(fixed_body["outfits"][0]["item_ids"]))
        self.assertEqual([], fixed_body["outfits"][0]["added_item_ids"])

    def test_ai_edit_outfit_save_and_feedback_flow(self):
        headers = self._register("Farah Test", "farah@example.com")
        sweater = self._add(headers, "Tops", (130, 130, 130), "Grey Sweater", "Grey", "semi-formal")
        jeans = self._add(headers, "Bottoms", (35, 65, 130), "Blue Jeans", "Blue", "casual")
        black_trousers = self._add(headers, "Bottoms", (20, 20, 20), "Black Trousers", "Black", "festive")
        beige_trousers = self._add(headers, "Bottoms", (220, 200, 165), "Beige Trousers", "Beige", "semi-formal")
        skirt = self._add(headers, "Bottoms", (200, 175, 150), "Pleated Skirt", "Beige", "semi-formal")
        bag = self._add(headers, "Bags", (45, 35, 30), "Brown Handbag", "Brown", "semi-formal")
        heels = self._add(headers, "Shoes", (20, 20, 20), "Black Heels", "Black", "festive")
        sneakers = self._add(headers, "Shoes", (245, 245, 240), "White Sneakers", "White", "casual")

        # Privacy check: Bob cannot AI-edit Farah's items
        self.assertEqual(
            422,
            self.client.post(
                "/outfits/ai-edit",
                headers=self.bob,
                json={"current_item_ids": [sweater, jeans], "instruction": "Add a bag"},
            ).status_code,
        )

        # 1. Add a complementary bag
        added = self.client.post(
            "/outfits/ai-edit",
            headers=headers,
            json={
                "current_item_ids": [sweater, jeans, sneakers],
                "locked_item_ids": [sweater],
                "instruction": "Add a bag that complements this look.",
            },
        )
        self.assertEqual(200, added.status_code, added.text)
        added_body = added.json()
        self.assertTrue(added_body["modified"])
        self.assertIn(bag, added_body["outfit"]["item_ids"])
        self.assertTrue({sweater, jeans, sneakers} < set(added_body["outfit"]["item_ids"]))

        # 2. Pair the same sweater with a skirt instead of jeans
        swapped = self.client.post(
            "/outfits/ai-edit",
            headers=headers,
            json={
                "current_item_ids": [sweater, jeans, bag],
                "locked_item_ids": [sweater],
                "instruction": "Can you pair the same sweater with a skirt instead of jeans?",
            },
        )
        self.assertEqual(200, swapped.status_code, swapped.text)
        swapped_body = swapped.json()
        self.assertTrue(swapped_body["modified"])
        self.assertIn(sweater, swapped_body["outfit"]["item_ids"])
        self.assertIn(skirt, swapped_body["outfit"]["item_ids"])
        self.assertIn(bag, swapped_body["outfit"]["item_ids"])
        self.assertNotIn(jeans, swapped_body["outfit"]["item_ids"])

        # 3. Replace black trousers with something lighter
        lighter = self.client.post(
            "/outfits/ai-edit",
            headers=headers,
            json={
                "current_item_ids": [sweater, black_trousers, bag],
                "locked_item_ids": [sweater],
                "instruction": "Replace the black trousers with something lighter.",
            },
        )
        self.assertEqual(200, lighter.status_code, lighter.text)
        lighter_body = lighter.json()
        self.assertTrue(lighter_body["modified"])
        self.assertIn(beige_trousers, lighter_body["outfit"]["item_ids"])
        self.assertNotIn(black_trousers, lighter_body["outfit"]["item_ids"])

        # 4. Make outfit more casual
        casual = self.client.post(
            "/outfits/ai-edit",
            headers=headers,
            json={
                "current_item_ids": [sweater, black_trousers, heels],
                "locked_item_ids": [sweater],
                "instruction": "Make this outfit more casual.",
            },
        )
        self.assertEqual(200, casual.status_code, casual.text)
        casual_body = casual.json()
        self.assertTrue(casual_body["modified"])
        self.assertIn(sweater, casual_body["outfit"]["item_ids"])
        self.assertNotEqual(
            {sweater, black_trousers, heels}, set(casual_body["outfit"]["item_ids"])
        )

        # 5. Remove the handbag
        removed = self.client.post(
            "/outfits/ai-edit",
            headers=headers,
            json={
                "current_item_ids": [sweater, jeans, bag],
                "locked_item_ids": [sweater],
                "instruction": "Remove the handbag.",
            },
        )
        self.assertEqual(200, removed.status_code, removed.text)
        removed_body = removed.json()
        self.assertTrue(removed_body["modified"])
        self.assertEqual({sweater, jeans}, set(removed_body["outfit"]["item_ids"]))

        # 6. Request unavailable clothing (dupatta is not in Farah's wardrobe)
        missing = self.client.post(
            "/outfits/ai-edit",
            headers=headers,
            json={
                "current_item_ids": [sweater, jeans],
                "instruction": "Add a dupatta to this outfit.",
            },
        )
        self.assertEqual(200, missing.status_code, missing.text)
        missing_body = missing.json()
        self.assertFalse(missing_body["modified"])
        self.assertEqual("no_match", missing_body["status"])
        self.assertIsNone(missing_body["outfit"])
        self.assertIn("dupatta", missing_body["message"].lower())

        # 7. Save modified outfit & send like/dislike feedback
        final_ids = swapped_body["outfit"]["item_ids"]
        saved = self.client.post(
            "/outfits/",
            headers=headers,
            json={
                "outfit_name": "Edited Sweater & Skirt Look",
                "occasions": ["Casual"],
                "item_ids": final_ids,
            },
        )
        self.assertEqual(201, saved.status_code, saved.text)
        self.assertEqual(set(final_ids), {i["ItemId"] for i in saved.json()["Items"]})

        liked = self.client.post(
            "/recommendations/feedback",
            headers=headers,
            json={"item_ids": final_ids, "action": "like"},
        )
        self.assertEqual(200, liked.status_code, liked.text)
        self.assertTrue(liked.json()["liked"])

        disliked = self.client.post(
            "/recommendations/feedback",
            headers=headers,
            json={"item_ids": final_ids, "action": "dislike"},
        )
        self.assertEqual(200, disliked.status_code, disliked.text)
        self.assertFalse(disliked.json()["liked"])

    def test_coat_suggestion_and_manual_season_override(self):
        created = self.client.post(
            "/clothing",
            headers=self.alice,
            data={
                "category_id": str(self.category_ids["Outerwear"]),
                "item_name": "Lightweight cotton coat",
            },
        )
        self.assertEqual(201, created.status_code, created.text)
        item = created.json()
        self.assertEqual("winter", item["Season"])

        suggestion = self.client.post(
            "/clothing/season-suggestion",
            headers=self.alice,
            json={
                "category_id": self.category_ids["Outerwear"],
                "item_name": "Coat",
            },
        )
        self.assertEqual(200, suggestion.status_code, suggestion.text)
        self.assertEqual("winter", suggestion.json()["season"])

        updated = self.client.put(
            f"/clothing/{item['ItemId']}",
            headers=self.alice,
            data={"season": "summer"},
        )
        self.assertEqual(200, updated.status_code, updated.text)
        self.assertEqual("summer", updated.json()["Season"])

    def test_planner_date_assignment_update_delete_and_user_isolation(self):
        def create_outfit(headers, name):
            item_response = self.client.post(
                "/clothing",
                headers=headers,
                data={
                    "category_id": str(self.category_ids["Tops"]),
                    "item_name": name,
                },
            )
            self.assertEqual(201, item_response.status_code, item_response.text)
            saved = self.client.post(
                "/outfits/",
                headers=headers,
                json={
                    "outfit_name": name,
                    "occasions": ["Casual"],
                    "item_ids": [item_response.json()["ItemId"]],
                },
            )
            self.assertEqual(201, saved.status_code, saved.text)
            return saved.json()["OutfitId"]

        first_outfit = create_outfit(self.alice, "First planner look")
        replacement_outfit = create_outfit(self.alice, "Second planner look")
        date_path = "/planner/dates/2026-12-20"

        assigned = self.client.put(
            date_path,
            headers=self.alice,
            json={"outfit_id": first_outfit},
        )
        self.assertEqual(200, assigned.status_code, assigned.text)
        self.assertEqual(first_outfit, assigned.json()["OutfitId"])
        self.assertEqual(
            "2026-12-20",
            assigned.json()["AssignedDate"],
        )

        replaced = self.client.put(
            date_path,
            headers=self.alice,
            json={"outfit_id": replacement_outfit},
        )
        self.assertEqual(200, replaced.status_code, replaced.text)
        self.assertEqual(assigned.json()["AssignmentId"], replaced.json()["AssignmentId"])
        self.assertEqual(replacement_outfit, replaced.json()["OutfitId"])

        forbidden = self.client.put(
            date_path,
            headers=self.bob,
            json={"outfit_id": replacement_outfit},
        )
        self.assertEqual(404, forbidden.status_code)
        self.assertEqual([], self.client.get("/planner/dates", headers=self.bob).json())

        removed = self.client.delete(date_path, headers=self.alice)
        self.assertEqual(204, removed.status_code)
        self.assertEqual([], self.client.get("/planner/dates", headers=self.alice).json())


if __name__ == "__main__":
    unittest.main()
