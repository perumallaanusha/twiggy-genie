
import json

from backend.database import Base, engine, SessionLocal
from backend.models import Restaurant, Dish
from backend.dataset_loader import load_dataset


def initialize_database():

    print("Creating database schema if needed...")

    Base.metadata.create_all(bind=engine)

    db = SessionLocal()

    try:
        # Avoid duplicate imports when rerunning.
        if db.query(Restaurant).count() == 0:

            restaurants, dishes, intents = load_dataset()

            restaurant_objects = [
                Restaurant(**r) for r in restaurants
            ]

            db.add_all(restaurant_objects)
            db.flush()

            dish_objects = []

            for item in dishes:
                dish = item.copy()
                dish["allergens"] = json.dumps(
                    dish.get("allergens", [])
                )
                dish_objects.append(Dish(**dish))

            db.add_all(dish_objects)
            db.commit()

            print("Restaurants imported:", len(restaurants))
            print("Dishes imported:", len(dishes))

        else:
            print("Dataset already imported.")

        print("Total restaurants:", db.query(Restaurant).count())
        print("Total dishes:", db.query(Dish).count())

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    initialize_database()
