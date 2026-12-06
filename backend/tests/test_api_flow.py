"""End-to-end API tests: register/login, wardrobe CRUD, privacy between users,
compatibility gating, recommendations, feedback and inspiration.

Runs against an in-memory SQLite database (stand-in for SQL Server) with the
heavy ML pieces (CLIP, rembg) replaced by deterministic fakes, so it needs no
GPU, model download or SQL Server. Run from the backend folder:

    python -m unittest discover -s tests -v
"""
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "ml"))
os.environ.setdefault("SECRET_KEY", "test-secret-key-for-unit-tests")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402
from sqlalchemy import create_engine, event  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import database  # noqa: E402
import models.clothing  # noqa: E402,F401
import models.feedback  # noqa: E402,F401
import models.outfit  # noqa: E402,F401
import models.user  # noqa: E402,F401
from models.clothing import ClothingCategory  # noqa: E402

CATEGORIES = [
    "Tops", "Bottoms", "Dresses", "Outerwear", "Shoes", "Bags", "Accessories",
    "Kurti", "Kameez", "Shalwar", "Dupatta", "Shalwar Kameez",
]  # model-only categories (Lehenga, Saree, ...) are created on demand


def _png(color) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buffer, format="PNG")
    return buffer.getvalue()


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
        again = self.client.post(
            "/recommendations", headers=headers, json={"max_results": 20}
        ).json()
        self.assertNotIn(first, [r["item_ids"] for r in again["recommendations"]])

        # Bob's feedback endpoint can't see/clear Cara's dislikes.
        self.assertEqual(204, self.client.delete("/recommendations/feedback", headers=self.bob).status_code)
        still = self.client.post(
            "/recommendations", headers=headers, json={"max_results": 20}
        ).json()
        self.assertNotIn(first, [r["item_ids"] for r in still["recommendations"]])

        festive = self.client.post(
            "/recommendations", headers=headers,
            json={"occasion": "Festive", "piece_counts": [2]},
        ).json()
        self.assertEqual("Festive", festive["occasion"])
        self.assertTrue(all(r["piece_count"] == 2 for r in festive["recommendations"]))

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
                json={"item_ids": target["item_ids"], "action": "not_for_occasion",
                      "occasion": "Mehndi night", "template": target["template"],
                      "style": target["style"]},
            )
            self.assertEqual(200, response.status_code, response.text)
            again = self.client.post(
                "/recommendations", headers=headers, json={"occasion": "Mehndi night"}
            ).json()
            self.assertNotIn(target["item_ids"], [r["item_ids"] for r in again["recommendations"]])
        missing = self.client.post(
            "/recommendations/feedback", headers=headers,
            json={"item_ids": first, "action": "not_for_occasion"},
        )
        self.assertEqual(422, missing.status_code)

        bad = self.client.post(
            "/recommendations", headers=headers, json={"piece_counts": [5]}
        )
        self.assertEqual(422, bad.status_code)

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
        with patch.object(looks, "UPLOAD_DIRECTORY", Path(self.tmp.name)), patch.object(
            looks, "CUTOUT_DIRECTORY", Path(self.tmp.name) / "cutouts"
        ), patch.object(looks, "LOOK_DIRECTORY", Path(self.tmp.name) / "looks"), patch(
            "routers.clothing._make_cutout", return_value=None
        ):
            first = self.client.post(
                "/outfits/styled-look", headers=self.alice, json={"item_ids": [top, jeans]}
            )
            self.assertEqual(200, first.status_code, first.text)
            self.assertFalse(first.json()["cached"])
            again = self.client.post(
                "/outfits/styled-look", headers=self.alice, json={"item_ids": [jeans, top]}
            )
            self.assertTrue(again.json()["cached"])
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

    def test_detect_endpoint_suggests_category(self):
        response = self.client.post(
            "/clothing/detect", headers=self.alice,
            files={"image": ("x.png", _png((255, 0, 0)), "image/png")},
        )
        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertGreaterEqual(len(body["suggestions"]), 1)
        self.assertTrue(body["item_name"])
        self.assertTrue(body["color_hex"].startswith("#"))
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


if __name__ == "__main__":
    unittest.main()
