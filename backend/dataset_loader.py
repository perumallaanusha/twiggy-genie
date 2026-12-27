
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def load_json(filename):
    """Load a JSON file from the data directory."""
    file_path = DATA_DIR / filename

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_dataset():
    """Load all official Twiggy Genie datasets."""

    restaurants = load_json("restaurants.json")
    dishes = load_json("dishes.json")
    intents = load_json("intents.json")

    return restaurants, dishes, intents


def validate_dataset(restaurants, dishes, intents):

    errors = []

    # Check expected record counts
    if len(restaurants) != 120:
        errors.append(f"Expected 120 restaurants, got {len(restaurants)}")

    if len(dishes) != 3000:
        errors.append(f"Expected 3000 dishes, got {len(dishes)}")

    if len(intents) != 40:
        errors.append(f"Expected 40 intents, got {len(intents)}")

    # Check duplicate IDs
    restaurant_ids = [r["id"] for r in restaurants]
    dish_ids = [d["id"] for d in dishes]

    if len(restaurant_ids) != len(set(restaurant_ids)):
        errors.append("Duplicate restaurant IDs found")

    if len(dish_ids) != len(set(dish_ids)):
        errors.append("Duplicate dish IDs found")

    # Check restaurant references
    known_restaurants = set(restaurant_ids)

    for dish in dishes:
        if dish["restaurant_id"] not in known_restaurants:
            errors.append(
                f"Dish {dish['id']} references an unknown restaurant"
            )

    # Check required dish information
    for dish in dishes:
        if not dish.get("name"):
            errors.append(f"Dish {dish['id']} has no name")

        if dish.get("price", 0) < 0:
            errors.append(f"Dish {dish['id']} has invalid price")

        if dish.get("veg_type") not in ["veg", "egg", "nonveg"]:
            errors.append(f"Dish {dish['id']} has invalid veg_type")

        if not isinstance(dish.get("allergens"), list):
            errors.append(f"Dish {dish['id']} has invalid allergens")

    return errors


def main():

    print("=" * 50)
    print("TWIGGY GENIE DATASET LOADER")
    print("=" * 50)

    restaurants, dishes, intents = load_dataset()

    print(f"Restaurants loaded: {len(restaurants)}")
    print(f"Dishes loaded: {len(dishes)}")
    print(f"Sample intents loaded: {len(intents)}")

    errors = validate_dataset(restaurants, dishes, intents)

    if errors:
        print("\nDATASET VALIDATION FAILED")

        for error in errors:
            print("-", error)

        raise SystemExit(1)

    print("\nDATASET VALIDATION PASSED")

    print("\nCities available:")

    cities = sorted(set(r["city"] for r in restaurants))

    for city in cities:
        print("-", city)

    print("\nAll official dataset records are ready.")


if __name__ == "__main__":
    main()
