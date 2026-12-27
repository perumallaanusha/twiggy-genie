"""Regression tests for the existing Twiggy Genie commerce contracts.

All database tests use an in-memory SQLite database. They never open or modify
the application's local twiggy_genie.db file.
"""

import json
import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.auth import hash_password, hash_token, verify_password
from backend.cart import (
    add_item,
    get_cart_details,
    remove_item,
    update_item_quantity,
    validate_dish_for_user,
)
from backend.commerce import get_restaurant_menu, search_restaurants
from backend.database import Base
from backend.models import Cart, Dish, Order, Restaurant, User
from backend.orders import (
    cancel_order,
    place_order,
    preview_cancel_order,
    preview_order,
    track_order,
)


class BaselineContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        cls.Session = sessionmaker(bind=cls.engine, expire_on_commit=False)

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
        Base.metadata.create_all(self.engine)
        self.db = self.Session()
        self.user = User(
            diet="veg",
            allergens=json.dumps(["peanut"]),
            city="Bengaluru",
            budget=500,
        )
        self.restaurant = Restaurant(
            id="R_TEST",
            name="Test Kitchen",
            city="Bengaluru",
            cuisine="Indian",
            rating=4.5,
            is_open=True,
            price_band=2,
            lat=12.97,
            lng=77.59,
        )
        self.db.add_all([self.user, self.restaurant])
        self.db.flush()
        self.db.add(Cart(user_id=self.user.id))
        self.safe_dish = Dish(
            id="D_SAFE",
            restaurant_id=self.restaurant.id,
            name="Vegetable Bowl",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens='["dairy"]',
            price=150,
            prep_minutes=15,
            rating=4.7,
        )
        self.blocked_dish = Dish(
            id="D_PEANUT",
            restaurant_id=self.restaurant.id,
            name="Peanut Curry",
            veg_type="veg",
            jain_friendly=True,
            spice_level=2,
            allergens='["peanut"]',
            price=80,
            prep_minutes=20,
            rating=4.0,
        )
        self.meat_dish = Dish(
            id="D_MEAT",
            restaurant_id=self.restaurant.id,
            name="Chicken Curry",
            veg_type="nonveg",
            jain_friendly=False,
            spice_level=3,
            allergens="[]",
            price=200,
            prep_minutes=25,
            rating=4.2,
        )
        self.db.add_all([self.safe_dish, self.blocked_dish, self.meat_dish])
        self.db.commit()

    def tearDown(self):
        self.db.close()
        Base.metadata.drop_all(self.engine)

    def test_password_and_token_helpers(self):
        stored = hash_password("correct horse battery staple")
        self.assertTrue(verify_password("correct horse battery staple", stored))
        self.assertFalse(verify_password("wrong password", stored))
        self.assertNotEqual(hash_token("token"), "token")

    def test_restaurant_search_applies_city_cuisine_rating_price_and_open_filters(self):
        closed = Restaurant(
            id="R_CLOSED", name="Closed Kitchen", city="Bengaluru",
            cuisine="Indian", rating=5.0, is_open=False, price_band=1,
        )
        self.db.add(closed)
        self.db.commit()

        found = search_restaurants(
            self.db,
            city="Bengaluru",
            cuisine="ind",
            min_rating=4.0,
            max_price_band=2,
        )
        self.assertEqual([r.id for r in found], ["R_TEST"])

    def test_location_search_filters_by_radius_and_sorts_nearest_first(self):
        near = Restaurant(
            id="R_NEAR", name="Nearby Kitchen", city="Mysuru",
            cuisine="Indian", rating=3.8, is_open=True, price_band=2,
            lat=12.981, lng=77.59,
        )
        far = Restaurant(
            id="R_FAR", name="Far Kitchen", city="Bengaluru",
            cuisine="Indian", rating=5.0, is_open=True, price_band=2,
            lat=13.1, lng=77.59,
        )
        self.db.add_all([near, far])
        self.db.commit()

        found = search_restaurants(
            self.db,
            user_lat=12.97,
            user_lng=77.59,
            radius_km=2,
        )
        self.assertEqual([restaurant.id for restaurant in found], ["R_TEST", "R_NEAR"])

    def test_location_search_requires_valid_coordinate_pair(self):
        with self.assertRaisesRegex(ValueError, "Both latitude and longitude"):
            search_restaurants(self.db, user_lat=12.97)
        with self.assertRaisesRegex(ValueError, "Coordinates are required"):
            search_restaurants(self.db, radius_km=2)

    def test_menu_filters_diet_allergens_price_and_missing_restaurant(self):
        menu = get_restaurant_menu(
            self.db,
            self.restaurant.id,
            diet="veg",
            exclude_allergens=["peanut"],
            max_price=175,
        )
        self.assertEqual([dish.id for dish in menu], ["D_SAFE"])
        self.assertIsNone(get_restaurant_menu(self.db, "missing"))

    def test_menu_fails_closed_on_invalid_diet_or_allergen_metadata(self):
        self.assertEqual(
            get_restaurant_menu(self.db, self.restaurant.id, diet="unknown"), []
        )
        malformed = Dish(
            id="D_BAD_ALLERGENS",
            restaurant_id=self.restaurant.id,
            name="Unknown Ingredients",
            veg_type="veg",
            jain_friendly=True,
            spice_level=1,
            allergens="not-json",
            price=50,
            prep_minutes=10,
            rating=4.0,
        )
        self.db.add(malformed)
        self.db.commit()
        menu = get_restaurant_menu(
            self.db, self.restaurant.id, diet="veg"
        )
        self.assertNotIn("D_BAD_ALLERGENS", {dish.id for dish in menu})

    def test_cart_rejects_diet_and_allergen_conflicts(self):
        allowed, _ = validate_dish_for_user(
            self.safe_dish, self.restaurant, self.user
        )
        self.assertTrue(allowed)
        item, error = add_item(self.db, self.user, "D_PEANUT", 1)
        self.assertIsNone(item)
        self.assertIn("allergen", error.lower())
        item, error = add_item(self.db, self.user, "D_MEAT", 1)
        self.assertIsNone(item)
        self.assertIn("dietary", error.lower())

        self.user.diet = "jain"
        self.db.commit()
        non_jain = Dish(
            id="D_NON_JAIN", restaurant_id=self.restaurant.id,
            name="Non Jain Veg", veg_type="veg", jain_friendly=False,
            spice_level=1, allergens="[]", price=50,
            prep_minutes=10, rating=4.0,
        )
        self.db.add(non_jain)
        self.db.commit()
        item, error = add_item(self.db, self.user, "D_NON_JAIN", 1)
        self.assertIsNone(item)
        self.assertIn("Jain-friendly", error)

    def test_order_preview_rechecks_allergens_added_after_cart_mutation(self):
        self.user.allergens = "[]"
        self.db.commit()
        _, error = add_item(self.db, self.user, "D_SAFE", 1)
        self.assertIsNone(error)
        self.user.allergens = json.dumps(["dairy"])
        self.db.commit()
        preview, error = preview_order(self.db, self.user)
        self.assertIsNone(preview)
        self.assertIn("allergen", error.lower())
        cart = get_cart_details(self.db, self.user)
        self.assertFalse(cart["items"][0]["is_allowed"])
        self.assertIn("allergen", cart["items"][0]["validation_message"].lower())

    def test_cart_add_update_remove_and_subtotal(self):
        item, error = add_item(self.db, self.user, "D_SAFE", 2)
        self.assertIsNone(error)
        self.assertEqual(item.quantity, 2)
        self.assertTrue(update_item_quantity(self.db, self.user, "D_SAFE", 3))
        details = get_cart_details(self.db, self.user)
        self.assertEqual(details["item_count"], 3)
        self.assertEqual(details["subtotal"], 450)
        self.assertTrue(remove_item(self.db, self.user, "D_SAFE"))
        self.assertEqual(get_cart_details(self.db, self.user)["items"], [])

    def test_order_requires_preview_confirmation_and_confirmation_is_single_use(self):
        _, error = add_item(self.db, self.user, "D_SAFE", 1)
        self.assertIsNone(error)
        result, error = preview_order(self.db, self.user)
        self.assertIsNone(error)
        self.assertTrue(result["requires_user_confirmation"])
        self.assertEqual(result["subtotal"], 150)

        placed, error = place_order(
            self.db, self.user, "not-a-confirmation-id", user_confirmed=True
        )
        self.assertIsNone(placed)
        self.assertEqual(error, "Invalid confirmation ID")

        placed, error = place_order(
            self.db, self.user, result["confirmation_id"]
        )
        self.assertIsNone(placed)
        self.assertIn("Explicit user confirmation", error)

        placed, error = place_order(
            self.db, self.user, result["confirmation_id"], user_confirmed=True
        )
        self.assertIsNone(error)
        self.assertEqual(placed["status"], "PLACED")
        self.assertIsNotNone(track_order(self.db, self.user, placed["order_id"])[0])
        repeated, error = place_order(
            self.db, self.user, result["confirmation_id"], user_confirmed=True
        )
        self.assertIsNone(repeated)
        self.assertIn("already been used", error)

    def test_existing_order_cancellation_requires_scoped_single_use_confirmation(self):
        placed = Order(user_id=self.user.id, status="PLACED", total_amount=150)
        self.db.add(placed)
        self.db.commit()
        result, error = cancel_order(self.db, self.user, placed.id)
        self.assertIsNone(result)
        self.assertIn("confirmation", error.lower())

        preview, error = preview_cancel_order(self.db, self.user, placed.id)
        self.assertIsNone(error)
        self.assertTrue(preview["requires_user_confirmation"])
        result, error = cancel_order(
            self.db, self.user, placed.id, preview["confirmation_id"]
        )
        self.assertIsNone(error)
        self.assertEqual(result["status"], "CANCELLED")
        repeated, error = cancel_order(
            self.db, self.user, placed.id, preview["confirmation_id"]
        )
        self.assertIsNone(repeated)
        self.assertIn("already been used", error)

        delivered = Order(user_id=self.user.id, status="DELIVERED", total_amount=150)
        self.db.add(delivered)
        self.db.commit()
        result, error = preview_cancel_order(self.db, self.user, delivered.id)
        self.assertIsNone(result)
        self.assertIn("cannot be cancelled", error)

    def test_cancellation_confirmation_is_bound_to_user_order_and_status(self):
        placed = Order(user_id=self.user.id, status="PLACED", total_amount=150)
        another_user = User(
            diet="veg", allergens="[]", city="Bengaluru", budget=500
        )
        self.db.add_all([placed, another_user])
        self.db.commit()
        preview, error = preview_cancel_order(self.db, self.user, placed.id)
        self.assertIsNone(error)

        result, error = cancel_order(
            self.db, another_user, placed.id, preview["confirmation_id"]
        )
        self.assertIsNone(result)
        self.assertIn("Invalid cancellation confirmation", error)

        placed.status = "ACCEPTED"
        self.db.commit()
        result, error = cancel_order(
            self.db, self.user, placed.id, preview["confirmation_id"]
        )
        self.assertIsNone(result)
        self.assertIn("status changed", error)

        new_preview, error = preview_cancel_order(self.db, self.user, placed.id)
        self.assertIsNone(error)
        result, error = cancel_order(
            self.db, self.user, placed.id, new_preview["confirmation_id"]
        )
        self.assertIsNone(error)
        self.assertEqual(result["status"], "CANCELLED")

    def test_cart_enforces_user_budget_and_requires_explicit_override(self):
        self.user.budget = 100
        self.db.commit()
        item, error = add_item(self.db, self.user, "D_SAFE", 1)
        self.assertIsNone(item)
        self.assertIn("above your", error)
        self.assertEqual(get_cart_details(self.db, self.user)["item_count"], 0)

        item, error = add_item(
            self.db, self.user, "D_SAFE", 1, budget_confirmation=True
        )
        self.assertIsNone(error)
        self.assertEqual(item.quantity, 1)
        self.assertGreater(self.safe_dish.price, self.user.budget)

    def test_cart_quantity_update_enforces_budget_and_allows_explicit_override(self):
        _, error = add_item(self.db, self.user, "D_SAFE", 1)
        self.assertIsNone(error)
        self.user.budget = 200
        self.db.commit()
        self.assertFalse(update_item_quantity(self.db, self.user, "D_SAFE", 2))
        self.assertTrue(
            update_item_quantity(
                self.db, self.user, "D_SAFE", 2, budget_confirmation=True
            )
        )

    def test_order_enforces_actual_user_budget_even_below_2000(self):
        self.user.budget = 100
        self.db.commit()
        _, error = add_item(
            self.db, self.user, "D_SAFE", 1, budget_confirmation=True
        )
        self.assertIsNone(error)
        result, error = preview_order(self.db, self.user)
        self.assertIsNone(error)
        self.assertTrue(result["budget_confirmation_required"])
        placed, error = place_order(
            self.db, self.user, result["confirmation_id"], user_confirmed=True
        )
        self.assertIsNone(placed)
        self.assertIn("your ₹100.00 budget", error)
        placed, error = place_order(
            self.db,
            self.user,
            result["confirmation_id"],
            additional_budget_confirmation=True,
            user_confirmed=True,
        )
        self.assertIsNone(error)
        self.assertEqual(placed["status"], "PLACED")


if __name__ == "__main__":
    unittest.main()
